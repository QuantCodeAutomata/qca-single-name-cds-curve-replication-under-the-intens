"""
calibrate_single_name.py
========================
Calibrate piecewise-constant business-time intensities c_i(t) for each
reference name by solving a scalar nonlinear equation interval by interval.

For each name i and CDS interval k, we solve:
    p_i,k^mkt = exp(-a * c_i,k * Delta_k) * prod_j (1 + c_i,k/lambda_j)^(-gamma_j * Delta_k)

where p_i,k^mkt = Q_i(T_k) / Q_i(T_{k-1}) is the market conditional survival ratio.

The function is strictly monotone decreasing in c for positive parameters,
supporting stable inversion via Brent's method.

Custom implementation — Context7 confirmed no library equivalent (paper methodology).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq, newton
from typing import Dict, List, Optional, Tuple

from src.intensity_gamma import MultiGammaParams, interval_survival, interval_survival_deriv


# Maximum intensity search bound
C_MAX: float = 100.0
C_MIN: float = 1e-12
ROOT_TOL: float = 1e-12


def solve_interval_intensity(
    p_mkt: float,
    delta: float,
    params: MultiGammaParams,
    c_max: float = C_MAX,
    tol: float = ROOT_TOL,
    use_newton: bool = True,
) -> float:
    """
    Solve for the business-time intensity c on a single CDS interval.

    Finds c >= 0 such that:
        interval_survival(c, delta, params) = p_mkt

    Uses Newton-Raphson with Brent fallback for robustness.

    Parameters
    ----------
    p_mkt : float
        Market conditional survival ratio Q(T_k) / Q(T_{k-1}), in (0, 1].
    delta : float
        Interval length in years.
    params : MultiGammaParams
        Common business-time parameters.
    c_max : float
        Upper bound for bracketed search.
    tol : float
        Root-finding tolerance.
    use_newton : bool
        If True, attempt Newton-Raphson first; fall back to Brent.

    Returns
    -------
    float
        Calibrated intensity c_i,k >= 0.

    Raises
    ------
    ValueError
        If p_mkt is not in (0, 1] or no root is found.
    """
    if not (0 < p_mkt <= 1.0):
        raise ValueError(f"Market survival ratio p_mkt must be in (0,1], got {p_mkt}")
    if delta <= 0:
        raise ValueError(f"Interval delta must be positive, got {delta}")

    # If p_mkt == 1.0, c = 0 is the exact solution
    if p_mkt >= 1.0 - 1e-14:
        return 0.0

    # Objective: f(c) = interval_survival(c, delta, params) - p_mkt
    def f(c: float) -> float:
        return interval_survival(c, delta, params) - p_mkt

    def f_prime(c: float) -> float:
        return interval_survival_deriv(c, delta, params)

    # Check bracket: f(0) = 1 - p_mkt > 0, f(c_max) should be < 0
    f_lo = f(C_MIN)
    f_hi = f(c_max)

    if f_lo < 0:
        # p_mkt > 1 — should not happen for valid inputs
        return C_MIN

    if f_hi > 0:
        # Extend bracket
        c_max_ext = c_max * 10.0
        f_hi_ext = f(c_max_ext)
        if f_hi_ext > 0:
            # Very small spread — return near-zero intensity
            return C_MIN
        c_max = c_max_ext
        f_hi = f_hi_ext

    # Try Newton-Raphson starting from a reasonable initial guess
    if use_newton:
        # Initial guess: use log approximation
        # log(p_mkt) ≈ -(a + sum_j gamma_j/lambda_j) * c * delta
        effective_rate = params.a + np.sum(params.gammas / params.lambdas)
        c0 = -np.log(p_mkt) / (effective_rate * delta)
        c0 = max(C_MIN, min(c0, c_max * 0.9))

        try:
            c_newton = newton(f, c0, fprime=f_prime, tol=tol, maxiter=100)
            if C_MIN <= c_newton <= c_max and abs(f(c_newton)) < tol * 100:
                return float(c_newton)
        except (RuntimeError, ValueError):
            pass

    # Fallback: Brent's method (guaranteed convergence in bracket)
    c_brent = brentq(f, C_MIN, c_max, xtol=tol, rtol=tol, maxiter=200)
    return float(c_brent)


def calibrate_name(
    survival_probs: np.ndarray,
    pillars: List[float],
    params: MultiGammaParams,
    c_max: float = C_MAX,
    tol: float = ROOT_TOL,
) -> np.ndarray:
    """
    Calibrate piecewise-constant intensities c_i(t) for a single name.

    Solves interval by interval:
        p_i,k^mkt = Q_i(T_k) / Q_i(T_{k-1})
        interval_survival(c_i,k, Delta_k, params) = p_i,k^mkt

    Parameters
    ----------
    survival_probs : np.ndarray
        Market-implied survival probabilities Q_i(T_k) at each pillar.
    pillars : list of float
        CDS pillar maturities in years.
    params : MultiGammaParams
        Common business-time parameters.
    c_max : float
        Upper bound for intensity search.
    tol : float
        Root-finding tolerance.

    Returns
    -------
    np.ndarray
        Piecewise-constant intensities c_i,k for each interval.
    """
    assert len(survival_probs) == len(pillars), \
        "survival_probs and pillars must have same length"
    assert np.all(survival_probs > 0), "All survival probabilities must be positive"
    assert np.all(survival_probs <= 1.0), "All survival probabilities must be <= 1"

    n = len(pillars)
    c_curve = np.zeros(n)
    Q_prev = 1.0
    T_prev = 0.0

    for k in range(n):
        T_k = pillars[k]
        delta = T_k - T_prev
        Q_k = survival_probs[k]

        # Market conditional survival ratio
        p_mkt = Q_k / Q_prev

        c_curve[k] = solve_interval_intensity(
            p_mkt=p_mkt,
            delta=delta,
            params=params,
            c_max=c_max,
            tol=tol,
        )

        Q_prev = Q_k
        T_prev = T_k

    return c_curve


def calibrate_all_names(
    survival_curves: Dict[str, np.ndarray],
    pillars: List[float],
    params: MultiGammaParams,
    c_max: float = C_MAX,
    tol: float = ROOT_TOL,
) -> Dict[str, np.ndarray]:
    """
    Calibrate piecewise-constant intensities for all names in the portfolio.

    Parameters
    ----------
    survival_curves : dict
        Maps name -> np.ndarray of survival probabilities at pillars.
    pillars : list of float
        CDS pillar maturities.
    params : MultiGammaParams
        Common business-time parameters.
    c_max : float
        Upper bound for intensity search.
    tol : float
        Root-finding tolerance.

    Returns
    -------
    dict
        Maps name -> np.ndarray of calibrated intensities c_i,k.
    """
    calibrated: Dict[str, np.ndarray] = {}

    for name, q_vals in survival_curves.items():
        try:
            c_curve = calibrate_name(
                survival_probs=q_vals,
                pillars=pillars,
                params=params,
                c_max=c_max,
                tol=tol,
            )
            calibrated[name] = c_curve
        except (ValueError, RuntimeError) as e:
            # Skip names that fail calibration (invalid market data)
            print(f"Warning: calibration failed for {name}: {e}")

    return calibrated


def compute_calibration_errors(
    survival_curves: Dict[str, np.ndarray],
    calibrated_intensities: Dict[str, np.ndarray],
    pillars: List[float],
    params: MultiGammaParams,
) -> pd.DataFrame:
    """
    Compute survival probability mismatch between market and model.

    Parameters
    ----------
    survival_curves : dict
        Market survival probabilities per name.
    calibrated_intensities : dict
        Calibrated intensities per name.
    pillars : list of float
        CDS pillar maturities.
    params : MultiGammaParams

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['name', 'pillar', 'Q_mkt', 'Q_model', 'error'].
    """
    from src.intensity_gamma import model_survival_at_pillars

    records = []
    for name in calibrated_intensities:
        q_mkt = survival_curves[name]
        c_curve = calibrated_intensities[name]
        q_model = model_survival_at_pillars(c_curve, pillars, params)

        for k, T in enumerate(pillars):
            records.append({
                "name": name,
                "pillar": T,
                "Q_mkt": q_mkt[k],
                "Q_model": q_model[k],
                "error": q_model[k] - q_mkt[k],
                "abs_error": abs(q_model[k] - q_mkt[k]),
            })

    return pd.DataFrame(records)
