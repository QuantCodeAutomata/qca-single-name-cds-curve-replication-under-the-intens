"""
gaussian_bc.py
==============
Gaussian copula base-correlation engine for converting between tranche prices
and implied base correlations.

The standard Gaussian copula model for CDO pricing:
  - Conditional on a common factor M ~ N(0,1), defaults are independent.
  - Default probability for name i: p_i(rho) = Phi((Phi^{-1}(q_i) - sqrt(rho)*M) / sqrt(1-rho))
  - Portfolio loss distribution is computed via recursive convolution.
  - Base correlation: the single correlation rho that prices the [0, K] tranche.

This is the market quoting convention, NOT the calibration model.

Custom implementation — Context7 confirmed no library equivalent for this
exact Gaussian copula base-correlation inversion.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq
from typing import List, Tuple, Optional, Dict


def gaussian_conditional_default_prob(
    q_i: float,
    rho: float,
    m: float,
) -> float:
    """
    Conditional default probability for name i given common factor M=m.

    p_i(rho | M=m) = Phi((Phi^{-1}(q_i) - sqrt(rho)*m) / sqrt(1-rho))

    Parameters
    ----------
    q_i : float
        Unconditional default probability (1 - survival probability).
    rho : float
        Base correlation in [0, 1).
    m : float
        Common factor realization.

    Returns
    -------
    float
        Conditional default probability.
    """
    if q_i <= 0:
        return 0.0
    if q_i >= 1:
        return 1.0
    threshold = norm.ppf(q_i)
    return float(norm.cdf((threshold - np.sqrt(rho) * m) / np.sqrt(1.0 - rho)))


def portfolio_loss_distribution_gaussian(
    default_probs: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    rho: float,
    n_factor_points: int = 100,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute portfolio loss distribution under one-factor Gaussian copula
    using numerical integration over the common factor.

    Parameters
    ----------
    default_probs : np.ndarray
        Unconditional default probabilities (1 - Q_i(T)) for each name.
    lgds : np.ndarray
        Loss given default per name (1 - recovery).
    notionals : np.ndarray
        Notional weights per name.
    rho : float
        Base correlation.
    n_factor_points : int
        Number of Gauss-Hermite quadrature points.

    Returns
    -------
    loss_grid : np.ndarray
        Discrete loss levels.
    loss_probs : np.ndarray
        Probability mass at each loss level.
    """
    n_names = len(default_probs)

    # Gauss-Hermite quadrature for E_M[f(M)]
    # M ~ N(0,1), so use standard Gauss-Hermite with transformation
    gh_points, gh_weights = np.polynomial.hermite.hermgauss(n_factor_points)
    # Transform: M = sqrt(2) * x, weight adjustment
    m_points = np.sqrt(2.0) * gh_points
    m_weights = gh_weights / np.sqrt(np.pi)

    # Discretize loss: each name contributes lgd_i * notional_i on default
    loss_amounts = lgds * notionals
    # Round to a grid for recursive convolution
    # Use a fine grid
    n_grid = 200
    loss_grid = np.linspace(0, 1, n_grid + 1)
    dl = loss_grid[1] - loss_grid[0]

    total_loss_probs = np.zeros(n_grid + 1)

    for m, w in zip(m_points, m_weights):
        # Conditional default probs
        cond_probs = np.array([
            gaussian_conditional_default_prob(q, rho, m)
            for q in default_probs
        ])

        # Recursive convolution for conditional loss distribution
        cond_loss_probs = np.zeros(n_grid + 1)
        cond_loss_probs[0] = 1.0  # Start: no defaults

        for i in range(n_names):
            p_i = cond_probs[i]
            l_i = loss_amounts[i]
            l_i_idx = int(np.round(l_i / dl))
            l_i_idx = min(l_i_idx, n_grid)

            if l_i_idx == 0:
                continue

            new_probs = np.zeros(n_grid + 1)
            for j in range(n_grid + 1):
                # No default for name i
                new_probs[j] += (1.0 - p_i) * cond_loss_probs[j]
                # Default for name i
                if j + l_i_idx <= n_grid:
                    new_probs[j + l_i_idx] += p_i * cond_loss_probs[j]
                else:
                    new_probs[n_grid] += p_i * cond_loss_probs[j]

            cond_loss_probs = new_probs

        total_loss_probs += w * cond_loss_probs

    return loss_grid, total_loss_probs


def expected_tranche_loss_gaussian(
    default_probs: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    attachment: float,
    detachment: float,
    rho: float,
    n_factor_points: int = 100,
) -> float:
    """
    Compute expected tranche loss under one-factor Gaussian copula.

    Parameters
    ----------
    default_probs : np.ndarray
        Unconditional default probabilities.
    lgds : np.ndarray
        Loss given default per name.
    notionals : np.ndarray
        Notional weights.
    attachment : float
    detachment : float
    rho : float
        Base correlation.
    n_factor_points : int

    Returns
    -------
    float
        Expected tranche loss as fraction of tranche notional.
    """
    loss_grid, loss_probs = portfolio_loss_distribution_gaussian(
        default_probs, lgds, notionals, rho, n_factor_points
    )

    tranche_width = detachment - attachment
    tranche_losses = np.clip(loss_grid - attachment, 0.0, tranche_width) / tranche_width
    etl = float(np.sum(tranche_losses * loss_probs))
    return etl


def tranche_price_from_base_correlation(
    default_probs_T: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    attachment: float,
    detachment: float,
    rho_base: float,
    maturity: float,
    discount_fn,
    premium_freq: float = 0.25,
    n_factor_points: int = 100,
) -> Dict[str, float]:
    """
    Compute tranche fair spread from base correlation using Gaussian copula.

    Uses the base-correlation convention: rho_base is the correlation for
    the [0, detachment] base tranche.

    Parameters
    ----------
    default_probs_T : np.ndarray
        Default probabilities at maturity T.
    lgds : np.ndarray
        Loss given default per name.
    notionals : np.ndarray
        Notional weights.
    attachment : float
    detachment : float
    rho_base : float
        Base correlation for [0, detachment] tranche.
    maturity : float
    discount_fn : callable
    premium_freq : float
    n_factor_points : int

    Returns
    -------
    dict
        Keys: 'etl', 'fair_spread', 'protection_leg_pv', 'premium_leg_annuity'.
    """
    # Expected tranche loss at maturity
    etl = expected_tranche_loss_gaussian(
        default_probs_T, lgds, notionals,
        attachment, detachment, rho_base, n_factor_points
    )

    tranche_width = detachment - attachment
    protection_pv = etl * tranche_width * discount_fn(maturity)

    # Premium leg annuity (simplified: assume constant survival of tranche)
    # More accurate: integrate expected surviving notional over payment dates
    pay_dates = np.arange(premium_freq, maturity + 1e-9, premium_freq)
    prem_ann = 0.0
    for t in pay_dates:
        # Approximate: use linear interpolation of ETL
        etl_t = etl * (t / maturity)  # rough approximation
        surviving = (1.0 - etl_t) * tranche_width
        prem_ann += discount_fn(t) * surviving * premium_freq

    fair_spread = protection_pv / prem_ann if prem_ann > 1e-12 else 0.0

    return {
        "etl": etl,
        "fair_spread": fair_spread,
        "protection_leg_pv": protection_pv,
        "premium_leg_annuity": prem_ann,
    }


def implied_base_correlation(
    target_etl: float,
    default_probs_T: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    attachment: float,
    detachment: float,
    n_factor_points: int = 100,
    rho_min: float = 1e-6,
    rho_max: float = 0.9999,
    tol: float = 1e-6,
) -> float:
    """
    Invert Gaussian copula to find implied base correlation matching target ETL.

    Parameters
    ----------
    target_etl : float
        Target expected tranche loss (fraction of tranche notional).
    default_probs_T : np.ndarray
        Default probabilities at maturity.
    lgds : np.ndarray
        Loss given default per name.
    notionals : np.ndarray
        Notional weights.
    attachment : float
    detachment : float
    n_factor_points : int
    rho_min : float
    rho_max : float
    tol : float

    Returns
    -------
    float
        Implied base correlation.
    """
    def objective(rho: float) -> float:
        etl = expected_tranche_loss_gaussian(
            default_probs_T, lgds, notionals,
            attachment, detachment, rho, n_factor_points
        )
        return etl - target_etl

    f_lo = objective(rho_min)
    f_hi = objective(rho_max)

    if f_lo * f_hi > 0:
        # No bracket found — return boundary
        if abs(f_lo) < abs(f_hi):
            return rho_min
        return rho_max

    rho_implied = brentq(objective, rho_min, rho_max, xtol=tol, rtol=tol)
    return float(rho_implied)


def compute_base_correlation_smile(
    tranche_etls: List[float],
    default_probs_T: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    attachments: List[float],
    detachments: List[float],
    n_factor_points: int = 80,
) -> np.ndarray:
    """
    Compute implied base correlations for all tranches.

    Parameters
    ----------
    tranche_etls : list of float
        Target expected tranche losses for each tranche.
    default_probs_T : np.ndarray
        Default probabilities at maturity.
    lgds : np.ndarray
        Loss given default per name.
    notionals : np.ndarray
        Notional weights.
    attachments : list of float
    detachments : list of float
    n_factor_points : int

    Returns
    -------
    np.ndarray
        Implied base correlations at each detachment point.
    """
    n_tranches = len(detachments)
    base_corrs = np.zeros(n_tranches)

    for k in range(n_tranches):
        try:
            base_corrs[k] = implied_base_correlation(
                target_etl=tranche_etls[k],
                default_probs_T=default_probs_T,
                lgds=lgds,
                notionals=notionals,
                attachment=attachments[k],
                detachment=detachments[k],
                n_factor_points=n_factor_points,
            )
        except (ValueError, RuntimeError):
            base_corrs[k] = np.nan

    return base_corrs
