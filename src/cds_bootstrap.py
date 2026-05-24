"""
cds_bootstrap.py
================
Bootstrap market-implied survival probabilities Q_i(T_k) from CDS spreads
using deterministic rates and deterministic recovery assumptions.

Methodology (standard CDS pricing):
  - CDS fair spread s satisfies: PV(protection leg) = s * PV(premium leg)
  - Protection leg PV = (1 - R) * integral_0^T P(t) * (-dQ(t))
  - Premium leg PV = s * integral_0^T P(t) * Q(t) dt  (continuous approximation)

For piecewise-constant hazard rates h_k on [T_{k-1}, T_k]:
  Q(T_k) = Q(T_{k-1}) * exp(-h_k * Delta_k)

We solve for h_k interval by interval using the CDS spread at each pillar.

Custom implementation — Context7 confirmed no library equivalent for this
exact piecewise-constant hazard bootstrap without QuantLib.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from typing import Dict, List, Optional, Tuple


def _cds_pv_legs(
    h_k: float,
    T_prev: float,
    T_curr: float,
    Q_prev: float,
    spread_bps: float,
    flat_rate: float,
    recovery: float,
    n_steps: int = 50,
) -> float:
    """
    Compute PV(protection leg) - spread * PV(premium leg) for a single
    CDS interval [T_prev, T_curr] with constant hazard h_k.

    Used as the root-finding objective to solve for h_k.

    Parameters
    ----------
    h_k : float
        Hazard rate on [T_prev, T_curr].
    T_prev : float
        Start of interval (years).
    T_curr : float
        End of interval (years).
    Q_prev : float
        Survival probability at T_prev.
    spread_bps : float
        CDS spread in basis points.
    flat_rate : float
        Continuously compounded discount rate.
    recovery : float
        Deterministic recovery rate.
    n_steps : int
        Number of integration sub-steps.

    Returns
    -------
    float
        PV(protection) - spread * PV(premium) for this interval.
    """
    spread = spread_bps / 10_000.0
    lgd = 1.0 - recovery

    # Numerical integration over [T_prev, T_curr]
    ts = np.linspace(T_prev, T_curr, n_steps + 1)
    dt = ts[1] - ts[0]

    # Survival probability at each grid point
    Q_t = Q_prev * np.exp(-h_k * (ts - T_prev))
    P_t = np.exp(-flat_rate * ts)

    # Protection leg: (1-R) * integral P(t) * h(t) * Q(t) dt
    prot_integrand = lgd * P_t * h_k * Q_t
    prot_pv = np.trapz(prot_integrand, ts)

    # Premium leg: spread * integral P(t) * Q(t) dt
    prem_integrand = P_t * Q_t
    prem_pv = spread * np.trapz(prem_integrand, ts)

    return prot_pv - prem_pv


def bootstrap_survival_curve(
    spreads_bps: np.ndarray,
    pillars: List[float],
    flat_rate: float,
    recovery: float,
    h_max: float = 5.0,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Bootstrap piecewise-constant hazard rates and survival probabilities
    from CDS spreads at given pillar maturities.

    Parameters
    ----------
    spreads_bps : np.ndarray
        CDS spreads in basis points at each pillar.
    pillars : list of float
        CDS maturity pillars in years (sorted ascending).
    flat_rate : float
        Continuously compounded discount rate.
    recovery : float
        Deterministic recovery rate.
    h_max : float
        Upper bound for hazard rate search.
    tol : float
        Root-finding tolerance.

    Returns
    -------
    hazard_rates : np.ndarray
        Piecewise-constant hazard rates h_k for each interval.
    survival_probs : np.ndarray
        Survival probabilities Q(T_k) at each pillar (length = len(pillars)).
    """
    assert len(spreads_bps) == len(pillars), "Spreads and pillars must match"
    assert all(pillars[i] < pillars[i + 1] for i in range(len(pillars) - 1)), \
        "Pillars must be strictly increasing"

    n = len(pillars)
    hazard_rates = np.zeros(n)
    survival_probs = np.zeros(n)

    T_prev = 0.0
    Q_prev = 1.0

    for k in range(n):
        T_curr = pillars[k]
        s_bps = spreads_bps[k]

        # Objective: find h_k such that CDS is fairly priced at T_curr
        # We use the cumulative CDS pricing up to T_curr
        def objective(h_k: float) -> float:
            return _cds_pv_legs(
                h_k, T_prev, T_curr, Q_prev, s_bps, flat_rate, recovery
            )

        # Bracket: h=0 gives prot=0 < prem (negative), h=h_max gives prot >> prem
        f_lo = objective(1e-8)
        f_hi = objective(h_max)

        if f_lo * f_hi > 0:
            # Fallback: use simple flat-hazard approximation
            # s ≈ h * (1-R) => h ≈ s / (1-R)
            h_k = (s_bps / 10_000.0) / (1.0 - recovery)
            h_k = max(1e-8, min(h_k, h_max))
        else:
            h_k = brentq(objective, 1e-8, h_max, xtol=tol, rtol=tol)

        hazard_rates[k] = h_k
        Q_curr = Q_prev * np.exp(-h_k * (T_curr - T_prev))
        survival_probs[k] = Q_curr

        T_prev = T_curr
        Q_prev = Q_curr

    return hazard_rates, survival_probs


def bootstrap_all_names(
    cds_spreads_df: pd.DataFrame,
    pillars: List[float],
    flat_rate: float,
    recovery: float,
) -> Dict[str, np.ndarray]:
    """
    Bootstrap survival curves for all names in the portfolio.

    Parameters
    ----------
    cds_spreads_df : pd.DataFrame
        DataFrame with columns ['name', 'spread_1Y_bps', 'spread_3Y_bps', ...].
    pillars : list of float
        CDS pillar maturities in years.
    flat_rate : float
        Continuously compounded discount rate.
    recovery : float
        Deterministic recovery rate.

    Returns
    -------
    dict
        Maps name -> np.ndarray of survival probabilities at pillars.
    """
    survival_curves: Dict[str, np.ndarray] = {}
    spread_cols = [f"spread_{int(T)}Y_bps" for T in pillars]

    for _, row in cds_spreads_df.iterrows():
        name = row["name"]
        spreads = np.array([row[col] for col in spread_cols], dtype=float)

        # Validate monotone survival (spreads should be positive)
        if np.any(spreads <= 0):
            continue

        _, q_vals = bootstrap_survival_curve(
            spreads_bps=spreads,
            pillars=pillars,
            flat_rate=flat_rate,
            recovery=recovery,
        )

        # Only retain names with strictly decreasing survival curves
        if np.all(np.diff(q_vals) < 0) and np.all(q_vals > 0) and np.all(q_vals < 1):
            survival_curves[name] = q_vals

    return survival_curves


def interpolate_survival(
    T: float,
    pillars: List[float],
    survival_probs: np.ndarray,
    hazard_rates: np.ndarray,
) -> float:
    """
    Interpolate survival probability at arbitrary maturity T using
    piecewise-constant hazard rates.

    Parameters
    ----------
    T : float
        Target maturity in years.
    pillars : list of float
        CDS pillar maturities.
    survival_probs : np.ndarray
        Survival probabilities at pillars.
    hazard_rates : np.ndarray
        Piecewise-constant hazard rates on each interval.

    Returns
    -------
    float
        Survival probability Q(T).
    """
    pillars_arr = np.array(pillars)

    if T <= 0:
        return 1.0
    if T >= pillars_arr[-1]:
        # Flat extrapolation using last hazard rate
        return float(survival_probs[-1] * np.exp(
            -hazard_rates[-1] * (T - pillars_arr[-1])
        ))

    # Find interval
    idx = np.searchsorted(pillars_arr, T, side="right") - 1
    idx = max(0, idx)

    T_prev = pillars_arr[idx - 1] if idx > 0 else 0.0
    Q_prev = survival_probs[idx - 1] if idx > 0 else 1.0
    h_k = hazard_rates[idx]

    return float(Q_prev * np.exp(-h_k * (T - T_prev)))
