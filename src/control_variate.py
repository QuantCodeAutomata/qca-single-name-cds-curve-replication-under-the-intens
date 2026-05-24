"""
control_variate.py
==================
Approximate control variate for variance reduction in Intensity Gamma
tranche pricing.

The paper's control variate for permutation-invariant products:
  1. Replace each time-varying c_i(t) over [0,T] by a constant c_i^* chosen
     so that the model matches the name's survival probability at maturity T.
  2. Conditional on I_T, default indicators are independent Bernoulli with
     survival probabilities exp(-c_i^* * I_T).
  3. Compute the conditional distribution of the number of defaults analytically
     via recursive convolution.
  4. Approximate all defaults as occurring at the midpoint T/2 to form an
     approximate tranche price.
  5. Use this approximate price as a control variate in the full MC simulation.

Custom implementation — Context7 confirmed no library equivalent (paper methodology).
"""

from __future__ import annotations

import numpy as np
from typing import List, Optional, Tuple, Dict

from src.intensity_gamma import MultiGammaParams
from src.gamma_subordinator import simulate_business_time_path
from src.market_conventions import tranche_loss_vectorized, generate_payment_schedule
from src.data_loader import FLAT_RATE


def compute_constant_intensity(
    survival_prob_T: float,
    I_T_mean: float,
) -> float:
    """
    Compute constant intensity c_i^* matching survival probability at T.

    From: E[exp(-c_i^* * I_T)] = Q_i(T)
    Approximation: exp(-c_i^* * E[I_T]) ≈ Q_i(T)
    => c_i^* = -log(Q_i(T)) / E[I_T]

    Parameters
    ----------
    survival_prob_T : float
        Target survival probability Q_i(T).
    I_T_mean : float
        Expected business time at maturity E[I_T].

    Returns
    -------
    float
        Constant intensity c_i^*.
    """
    if survival_prob_T <= 0 or survival_prob_T >= 1:
        return 0.0
    if I_T_mean <= 0:
        return 0.0
    return float(-np.log(survival_prob_T) / I_T_mean)


def conditional_default_probs(
    c_stars: np.ndarray,
    I_T: float,
) -> np.ndarray:
    """
    Compute conditional default probabilities given I_T.

    p_i(I_T) = 1 - exp(-c_i^* * I_T)

    Parameters
    ----------
    c_stars : np.ndarray
        Shape (n_names,). Constant intensities.
    I_T : float
        Business time realization at maturity.

    Returns
    -------
    np.ndarray
        Shape (n_names,). Conditional default probabilities.
    """
    return 1.0 - np.exp(-c_stars * I_T)


def recursive_loss_distribution(
    cond_default_probs: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    n_grid: int = 200,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute conditional portfolio loss distribution via recursive convolution.

    Given independent Bernoulli defaults with probabilities p_i,
    compute the distribution of portfolio loss L = sum_i (1-R_i)*n_i * 1(default_i).

    Parameters
    ----------
    cond_default_probs : np.ndarray
        Shape (n_names,). Conditional default probabilities.
    lgds : np.ndarray
        Shape (n_names,). Loss given default per name.
    notionals : np.ndarray
        Shape (n_names,). Notional weights.
    n_grid : int
        Number of grid points for loss distribution.

    Returns
    -------
    loss_grid : np.ndarray
        Loss levels from 0 to 1.
    loss_probs : np.ndarray
        Probability mass at each loss level.
    """
    loss_amounts = lgds * notionals
    loss_grid = np.linspace(0, 1, n_grid + 1)
    dl = loss_grid[1] - loss_grid[0]

    # Initialize: no defaults
    probs = np.zeros(n_grid + 1)
    probs[0] = 1.0

    for i in range(len(cond_default_probs)):
        p_i = cond_default_probs[i]
        l_i = loss_amounts[i]
        l_i_idx = int(np.round(l_i / dl))
        l_i_idx = min(l_i_idx, n_grid)

        if l_i_idx == 0 or p_i < 1e-15:
            continue

        new_probs = np.zeros(n_grid + 1)
        # No default
        new_probs += (1.0 - p_i) * probs
        # Default: shift by l_i_idx
        new_probs[l_i_idx:] += p_i * probs[:n_grid + 1 - l_i_idx]
        # Overflow to last bucket
        if l_i_idx > 0:
            new_probs[n_grid] += p_i * np.sum(probs[n_grid + 1 - l_i_idx:])

        probs = new_probs

    return loss_grid, probs


def approximate_tranche_price_cv(
    I_T_paths: np.ndarray,
    c_stars: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    attachment: float,
    detachment: float,
    maturity: float,
    flat_rate: float = FLAT_RATE,
    n_grid: int = 150,
) -> np.ndarray:
    """
    Compute approximate tranche price for each path using the control variate.

    Approximation: all defaults occur at T/2 (midpoint of product life).

    Parameters
    ----------
    I_T_paths : np.ndarray
        Shape (n_paths,). Business time at maturity for each path.
    c_stars : np.ndarray
        Shape (n_names,). Constant intensities.
    lgds : np.ndarray
        Shape (n_names,). Loss given default.
    notionals : np.ndarray
        Shape (n_names,). Notional weights.
    attachment : float
    detachment : float
    maturity : float
    flat_rate : float
    n_grid : int

    Returns
    -------
    np.ndarray
        Shape (n_paths,). Approximate tranche protection PV for each path.
    """
    n_paths = len(I_T_paths)
    tranche_width = detachment - attachment
    t_mid = maturity / 2.0
    discount_mid = np.exp(-flat_rate * t_mid)

    approx_pvs = np.zeros(n_paths)

    for path_idx in range(n_paths):
        I_T = I_T_paths[path_idx]
        cond_probs = conditional_default_probs(c_stars, I_T)
        loss_grid, loss_probs = recursive_loss_distribution(
            cond_probs, lgds, notionals, n_grid
        )
        # Expected tranche loss
        tranche_losses = np.clip(loss_grid - attachment, 0.0, tranche_width) / tranche_width
        etl = float(np.sum(tranche_losses * loss_probs))
        # Approximate protection PV: ETL * tranche_width * P(T/2)
        approx_pvs[path_idx] = etl * tranche_width * discount_mid

    return approx_pvs


def price_tranche_with_control_variate(
    c_curves: np.ndarray,
    params: MultiGammaParams,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    pillars: List[float],
    maturity: float,
    attachment: float,
    detachment: float,
    survival_probs_T: np.ndarray,
    n_paths: int = 5000,
    flat_rate: float = FLAT_RATE,
    premium_freq: float = 0.25,
    seed: int = 42,
) -> Dict[str, float]:
    """
    Price a tranche using Monte Carlo with the approximate control variate.

    Parameters
    ----------
    c_curves : np.ndarray
        Shape (n_names, n_pillars). Calibrated intensities.
    params : MultiGammaParams
    recoveries : np.ndarray
    notionals : np.ndarray
    pillars : list of float
    maturity : float
    attachment : float
    detachment : float
    survival_probs_T : np.ndarray
        Shape (n_names,). Market survival probabilities at maturity T.
    n_paths : int
    flat_rate : float
    premium_freq : float
    seed : int

    Returns
    -------
    dict
        Keys: 'protection_leg_pv', 'premium_leg_annuity', 'fair_spread',
              'variance_reduction_ratio', 'se_plain', 'se_cv'.
    """
    from src.gamma_subordinator import simulate_default_times
    from src.portfolio_loss_mc import _align_c_curves

    rng = np.random.default_rng(seed)

    # Build time grid
    pillar_arr = np.array(pillars)
    time_grid = pillar_arr[pillar_arr <= maturity + 1e-9]
    if len(time_grid) == 0 or time_grid[-1] < maturity - 1e-9:
        time_grid = np.append(time_grid, maturity)
    time_grid = np.unique(time_grid)

    c_curves_used = _align_c_curves(c_curves, pillars, time_grid.tolist())

    # Simulate business-time paths
    I_paths = simulate_business_time_path(
        params, time_grid, n_paths, method="direct", rng=rng
    )

    # Simulate default times
    default_times = simulate_default_times(
        I_paths, time_grid, c_curves_used, time_grid, rng=rng
    )

    # Business time at maturity
    I_T_paths = I_paths[:, -1]

    # Expected business time at maturity
    I_T_mean = float(np.mean(I_T_paths))

    # Compute constant intensities for control variate
    lgds = 1.0 - recoveries
    c_stars = np.array([
        compute_constant_intensity(survival_probs_T[i], I_T_mean)
        for i in range(len(survival_probs_T))
    ])

    # Payment schedule
    pay_dates = generate_payment_schedule(maturity, premium_freq)
    tranche_width = detachment - attachment

    # Compute plain MC protection PVs
    prot_pvs_plain = np.zeros(n_paths)
    prem_anns = np.zeros(n_paths)

    for path_idx in range(n_paths):
        tau = default_times[path_idx]

        # Protection leg
        prot_pv = 0.0
        loss_before = 0.0
        sorted_idx = np.argsort(tau)
        for i in sorted_idx:
            if tau[i] > maturity:
                break
            lgd_i = lgds[i] * notionals[i]
            loss_after = loss_before + lgd_i
            tl_before = float(np.clip(loss_before - attachment, 0, tranche_width) / tranche_width)
            tl_after = float(np.clip(loss_after - attachment, 0, tranche_width) / tranche_width)
            delta_tl = tl_after - tl_before
            if delta_tl > 1e-15:
                prot_pv += delta_tl * tranche_width * np.exp(-flat_rate * tau[i])
            loss_before = loss_after

        prot_pvs_plain[path_idx] = prot_pv

        # Premium leg
        prem_ann = 0.0
        t_prev = 0.0
        for t_pay in pay_dates:
            loss_t = np.sum(lgds * notionals * (tau <= t_pay))
            tl_t = float(np.clip(loss_t - attachment, 0, tranche_width) / tranche_width)
            surviving = (1.0 - tl_t) * tranche_width
            dt = t_pay - t_prev
            prem_ann += np.exp(-flat_rate * t_pay) * surviving * dt
            t_prev = t_pay

        prem_anns[path_idx] = prem_ann

    # Compute control variate values
    cv_values = approximate_tranche_price_cv(
        I_T_paths, c_stars, lgds, notionals,
        attachment, detachment, maturity, flat_rate
    )

    # Control variate correction
    # E[cv] = mean of cv_values
    cv_mean = float(np.mean(cv_values))

    # Optimal beta for control variate
    cov_matrix = np.cov(prot_pvs_plain, cv_values)
    if cov_matrix[1, 1] > 1e-15:
        beta_opt = cov_matrix[0, 1] / cov_matrix[1, 1]
    else:
        beta_opt = 0.0

    # CV-corrected protection PVs
    prot_pvs_cv = prot_pvs_plain - beta_opt * (cv_values - cv_mean)

    mean_prot_plain = float(np.mean(prot_pvs_plain))
    mean_prot_cv = float(np.mean(prot_pvs_cv))
    mean_ann = float(np.mean(prem_anns))

    se_plain = float(np.std(prot_pvs_plain) / np.sqrt(n_paths))
    se_cv = float(np.std(prot_pvs_cv) / np.sqrt(n_paths))

    var_reduction = (se_plain ** 2) / (se_cv ** 2 + 1e-20)

    fair_spread = mean_prot_cv / mean_ann if mean_ann > 1e-12 else 0.0

    return {
        "protection_leg_pv": mean_prot_cv,
        "protection_leg_pv_plain": mean_prot_plain,
        "premium_leg_annuity": mean_ann,
        "fair_spread": fair_spread,
        "se_plain": se_plain,
        "se_cv": se_cv,
        "variance_reduction_ratio": var_reduction,
        "beta_opt": beta_opt,
        "cv_mean": cv_mean,
        "n_paths": n_paths,
    }
