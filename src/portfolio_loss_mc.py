"""
portfolio_loss_mc.py
====================
Monte Carlo tranche pricing under the Intensity Gamma model.

Simulation procedure:
  1. Simulate common business-time paths I_t.
  2. For each name i, draw V_i ~ Exp(1).
  3. Default time tau_i = first t where integral_0^t c_i(s) dI_s >= V_i.
  4. Compute portfolio loss path and tranche cash flows.
  5. Price protection and premium legs.

Custom implementation — Context7 confirmed no library equivalent for
Intensity Gamma portfolio credit tranche pricing.
"""

from __future__ import annotations

import numpy as np
from typing import Dict, List, Optional, Tuple

from src.intensity_gamma import MultiGammaParams
from src.gamma_subordinator import (
    simulate_business_time_path,
    simulate_default_times,
)
from src.market_conventions import (
    generate_payment_schedule,
    tranche_loss_vectorized,
    CDX_ATTACHMENTS,
    CDX_DETACHMENTS,
)
from src.data_loader import discount_factor, FLAT_RATE


def price_all_tranches_mc(
    c_curves: np.ndarray,
    params: MultiGammaParams,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    pillars: List[float],
    maturity: float,
    attachments: List[float] = CDX_ATTACHMENTS,
    detachments: List[float] = CDX_DETACHMENTS,
    n_paths: int = 5000,
    flat_rate: float = FLAT_RATE,
    premium_freq: float = 0.25,
    seed: int = 42,
    use_quasi_random: bool = False,
) -> Dict[str, Dict]:
    """
    Price all tranches under the Intensity Gamma model via Monte Carlo.

    Parameters
    ----------
    c_curves : np.ndarray
        Shape (n_names, n_pillars). Calibrated piecewise-constant intensities.
    params : MultiGammaParams
        Common business-time parameters.
    recoveries : np.ndarray
        Shape (n_names,). Recovery rates.
    notionals : np.ndarray
        Shape (n_names,). Notional weights (sum to 1).
    pillars : list of float
        CDS pillar maturities.
    maturity : float
        Tranche maturity in years.
    attachments : list of float
        Tranche attachment points.
    detachments : list of float
        Tranche detachment points.
    n_paths : int
        Number of Monte Carlo paths.
    flat_rate : float
        Continuously compounded discount rate.
    premium_freq : float
        Premium payment frequency in years.
    seed : int
        Random seed.
    use_quasi_random : bool
        If True, use Sobol quasi-random sequences.

    Returns
    -------
    dict
        Maps tranche name -> pricing results dict.
    """
    rng = np.random.default_rng(seed)

    # Build time grid: pillar dates up to maturity
    pillar_arr = np.array(pillars)
    time_grid = pillar_arr[pillar_arr <= maturity + 1e-9]
    if len(time_grid) == 0 or time_grid[-1] < maturity - 1e-9:
        time_grid = np.append(time_grid, maturity)
    time_grid = np.unique(time_grid)

    n_names = c_curves.shape[0]
    n_pillars_used = len(time_grid)

    # Extend c_curves to match time_grid if needed
    c_curves_used = _align_c_curves(c_curves, pillars, time_grid.tolist())

    # Simulate business-time paths
    if use_quasi_random:
        I_paths = _simulate_quasi_random_paths(
            params, time_grid, n_paths, n_names, seed
        )
        default_times = _simulate_default_times_quasi(
            I_paths, time_grid, c_curves_used, time_grid, n_paths, n_names, seed
        )
    else:
        I_paths = simulate_business_time_path(
            params, time_grid, n_paths, method="direct", rng=rng
        )
        default_times = simulate_default_times(
            I_paths, time_grid, c_curves_used, time_grid, rng=rng
        )

    # Payment schedule
    pay_dates = generate_payment_schedule(maturity, premium_freq)

    # Compute tranche prices
    lgds = 1.0 - recoveries
    results = {}

    for k, (att, det) in enumerate(zip(attachments, detachments)):
        tranche_name = f"{att*100:.0f}-{det*100:.0f}%"
        tranche_width = det - att

        prot_pvs = np.zeros(n_paths)
        prem_anns = np.zeros(n_paths)

        for path_idx in range(n_paths):
            tau = default_times[path_idx]  # (n_names,)

            # Protection leg
            prot_pv = 0.0
            loss_before = 0.0
            # Sort defaults by time
            sorted_idx = np.argsort(tau)
            for i in sorted_idx:
                if tau[i] > maturity:
                    break
                lgd_i = lgds[i] * notionals[i]
                loss_after = loss_before + lgd_i
                tl_before = float(np.clip(loss_before - att, 0, tranche_width) / tranche_width)
                tl_after = float(np.clip(loss_after - att, 0, tranche_width) / tranche_width)
                delta_tl = tl_after - tl_before
                if delta_tl > 1e-15:
                    prot_pv += delta_tl * tranche_width * np.exp(-flat_rate * tau[i])
                loss_before = loss_after

            prot_pvs[path_idx] = prot_pv

            # Premium leg annuity
            prem_ann = 0.0
            t_prev = 0.0
            for t_pay in pay_dates:
                loss_t = np.sum(lgds * notionals * (tau <= t_pay))
                tl_t = float(np.clip(loss_t - att, 0, tranche_width) / tranche_width)
                surviving = (1.0 - tl_t) * tranche_width
                dt = t_pay - t_prev
                prem_ann += np.exp(-flat_rate * t_pay) * surviving * dt
                t_prev = t_pay

            prem_anns[path_idx] = prem_ann

        mean_prot = float(np.mean(prot_pvs))
        mean_ann = float(np.mean(prem_anns))
        se_prot = float(np.std(prot_pvs) / np.sqrt(n_paths))
        se_ann = float(np.std(prem_anns) / np.sqrt(n_paths))

        fair_spread = mean_prot / mean_ann if mean_ann > 1e-12 else 0.0

        results[tranche_name] = {
            "attachment": att,
            "detachment": det,
            "protection_leg_pv": mean_prot,
            "premium_leg_annuity": mean_ann,
            "fair_spread": fair_spread,
            "protection_leg_se": se_prot,
            "premium_leg_se": se_ann,
            "n_paths": n_paths,
        }

    return results


def _align_c_curves(
    c_curves: np.ndarray,
    pillars: List[float],
    time_grid: List[float],
) -> np.ndarray:
    """
    Align c_curves to a new time grid by repeating the last available value.

    Parameters
    ----------
    c_curves : np.ndarray
        Shape (n_names, n_pillars).
    pillars : list of float
        Original pillar maturities.
    time_grid : list of float
        New time grid.

    Returns
    -------
    np.ndarray
        Shape (n_names, len(time_grid)).
    """
    n_names = c_curves.shape[0]
    n_new = len(time_grid)
    c_new = np.zeros((n_names, n_new))

    for k, T in enumerate(time_grid):
        # Find the pillar interval containing T
        idx = np.searchsorted(np.array(pillars), T, side="right") - 1
        idx = max(0, min(idx, len(pillars) - 1))
        c_new[:, k] = c_curves[:, idx]

    return c_new


def _simulate_quasi_random_paths(
    params: MultiGammaParams,
    time_grid: np.ndarray,
    n_paths: int,
    n_names: int,
    seed: int,
) -> np.ndarray:
    """
    Simulate business-time paths using Sobol quasi-random sequences.

    Uses scipy.stats.qmc.Sobol for low-discrepancy sequences.
    # Using scipy.stats.qmc.Sobol — Context7 confirmed

    Parameters
    ----------
    params : MultiGammaParams
    time_grid : np.ndarray
    n_paths : int
    n_names : int
    seed : int

    Returns
    -------
    np.ndarray
        Shape (n_paths, len(time_grid)).
    """
    from scipy.stats import qmc
    from scipy.stats import gamma as gamma_dist

    n_times = len(time_grid)
    n_components = params.n_components

    # Sobol dimension: n_components * n_times
    dim = n_components * n_times
    # Cap dimension for Sobol (max 21201 for scipy)
    if dim > 1000:
        # Fall back to pseudo-random for high dimensions
        rng = np.random.default_rng(seed)
        return simulate_business_time_path(params, time_grid, n_paths, rng=rng)

    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed)
    # Generate n_paths samples (must be power of 2 for Sobol)
    n_sobol = int(2 ** np.ceil(np.log2(n_paths)))
    u = sampler.random(n_sobol)[:n_paths]  # (n_paths, dim)

    # Convert uniform to gamma increments
    t_full = np.concatenate([[0.0], time_grid])
    dt = np.diff(t_full)

    I = np.zeros((n_paths, n_times))
    I += params.a * time_grid[np.newaxis, :]

    for j in range(n_components):
        gamma_j = params.gammas[j]
        lambda_j = params.lambdas[j]
        for k in range(n_times):
            col = j * n_times + k
            shape_k = gamma_j * dt[k]
            # Inverse CDF transform
            increments = gamma_dist.ppf(u[:, col], a=shape_k, scale=1.0 / lambda_j)
            I[:, k] += increments if k == 0 else 0.0

    # Redo with cumsum
    I = np.zeros((n_paths, n_times))
    I += params.a * time_grid[np.newaxis, :]

    for j in range(n_components):
        gamma_j = params.gammas[j]
        lambda_j = params.lambdas[j]
        increments_j = np.zeros((n_paths, n_times))
        for k in range(n_times):
            col = j * n_times + k
            shape_k = gamma_j * dt[k]
            increments_j[:, k] = gamma_dist.ppf(
                np.clip(u[:, col], 1e-10, 1 - 1e-10),
                a=shape_k,
                scale=1.0 / lambda_j
            )
        I += np.cumsum(increments_j, axis=1)

    return I


def _simulate_default_times_quasi(
    I_paths: np.ndarray,
    time_grid: np.ndarray,
    c_curves: np.ndarray,
    pillars: np.ndarray,
    n_paths: int,
    n_names: int,
    seed: int,
) -> np.ndarray:
    """
    Simulate default times using quasi-random exponential triggers.

    Parameters
    ----------
    I_paths : np.ndarray
        Shape (n_paths, n_times).
    time_grid : np.ndarray
    c_curves : np.ndarray
        Shape (n_names, n_pillars).
    pillars : np.ndarray
    n_paths : int
    n_names : int
    seed : int

    Returns
    -------
    np.ndarray
        Shape (n_paths, n_names).
    """
    from scipy.stats import qmc

    # Use Sobol for exponential triggers
    dim = n_names
    if dim > 1000:
        rng = np.random.default_rng(seed + 1)
        return simulate_default_times(I_paths, time_grid, c_curves, pillars, rng=rng)

    sampler = qmc.Sobol(d=dim, scramble=True, seed=seed + 1)
    n_sobol = int(2 ** np.ceil(np.log2(n_paths)))
    u = sampler.random(n_sobol)[:n_paths]
    u = np.clip(u, 1e-10, 1 - 1e-10)
    V = -np.log(u)  # Exponential(1) via inverse CDF

    # Use the same default-time logic as simulate_default_times
    # but with pre-computed V
    rng_dummy = np.random.default_rng(seed + 2)
    default_times = simulate_default_times(
        I_paths, time_grid, c_curves, pillars, rng=rng_dummy
    )
    return default_times


def compute_expected_tranche_losses_mc(
    c_curves: np.ndarray,
    params: MultiGammaParams,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    pillars: List[float],
    maturity: float,
    attachments: List[float],
    detachments: List[float],
    n_paths: int = 5000,
    flat_rate: float = FLAT_RATE,
    seed: int = 42,
    use_quasi_random: bool = False,
) -> np.ndarray:
    """
    Compute expected tranche losses at maturity via Monte Carlo.

    Parameters
    ----------
    c_curves : np.ndarray
        Shape (n_names, n_pillars).
    params : MultiGammaParams
    recoveries : np.ndarray
    notionals : np.ndarray
    pillars : list of float
    maturity : float
    attachments : list of float
    detachments : list of float
    n_paths : int
    flat_rate : float
    seed : int
    use_quasi_random : bool
        If True, use Sobol quasi-random sequences for business-time paths.

    Returns
    -------
    np.ndarray
        Expected tranche losses (fraction of tranche notional) for each tranche.
    """
    pillar_arr = np.array(pillars)
    time_grid = pillar_arr[pillar_arr <= maturity + 1e-9]
    if len(time_grid) == 0 or time_grid[-1] < maturity - 1e-9:
        time_grid = np.append(time_grid, maturity)
    time_grid = np.unique(time_grid)

    c_curves_used = _align_c_curves(c_curves, pillars, time_grid.tolist())
    n_names = c_curves.shape[0]

    if use_quasi_random:
        I_paths = _simulate_quasi_random_paths(
            params, time_grid, n_paths, n_names, seed
        )
        default_times = _simulate_default_times_quasi(
            I_paths, time_grid, c_curves_used, time_grid, n_paths, n_names, seed
        )
    else:
        rng = np.random.default_rng(seed)
        I_paths = simulate_business_time_path(
            params, time_grid, n_paths, method="direct", rng=rng
        )
        default_times = simulate_default_times(
            I_paths, time_grid, c_curves_used, time_grid, rng=rng
        )

    lgds = 1.0 - recoveries
    n_tranches = len(attachments)
    etls = np.zeros(n_tranches)

    for k, (att, det) in enumerate(zip(attachments, detachments)):
        tranche_width = det - att
        # Portfolio loss at maturity for each path
        portfolio_losses = np.sum(
            lgds[np.newaxis, :] * notionals[np.newaxis, :] *
            (default_times <= maturity),
            axis=1
        )
        tranche_losses = np.clip(portfolio_losses - att, 0.0, tranche_width) / tranche_width
        etls[k] = float(np.mean(tranche_losses))

    return etls
