"""
market_conventions.py
=====================
Standard CDX/iTraxx index tranche contract definitions and cash-flow conventions.

Tranche definitions (CDX IG standard):
  - Equity:   [0%, 3%]
  - Mezzanine: [3%, 6%], [6%, 9%], [9%, 12%]
  - Senior:   [12%, 22%]

Premium leg: quarterly payments on surviving tranche notional.
Protection leg: pays (loss - attachment) capped at (detachment - attachment)
                on each default event.

Custom implementation — Context7 confirmed no library equivalent for
Intensity Gamma tranche pricing conventions.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Dict


# Standard CDX IG 5Y tranche detachment points
CDX_ATTACHMENTS: List[float] = [0.00, 0.03, 0.06, 0.09, 0.12]
CDX_DETACHMENTS: List[float] = [0.03, 0.06, 0.09, 0.12, 0.22]
CDX_TRANCHE_NAMES: List[str] = ["0-3%", "3-6%", "6-9%", "9-12%", "12-22%"]

# Standard premium payment frequency (quarterly = 0.25 years)
PREMIUM_FREQ: float = 0.25


def generate_payment_schedule(
    maturity: float,
    freq: float = PREMIUM_FREQ,
) -> np.ndarray:
    """
    Generate quarterly premium payment dates.

    Parameters
    ----------
    maturity : float
        Tranche maturity in years.
    freq : float
        Payment frequency in years (default 0.25 = quarterly).

    Returns
    -------
    np.ndarray
        Array of payment dates in years.
    """
    n_payments = int(np.round(maturity / freq))
    return np.linspace(freq, maturity, n_payments)


def tranche_loss(
    portfolio_loss: float,
    attachment: float,
    detachment: float,
) -> float:
    """
    Compute tranche loss given portfolio loss fraction.

    Tranche loss = min(max(L - K_lo, 0), K_hi - K_lo) / (K_hi - K_lo)
    where L is portfolio loss fraction, K_lo = attachment, K_hi = detachment.

    Parameters
    ----------
    portfolio_loss : float
        Portfolio loss as fraction of total notional.
    attachment : float
        Tranche attachment point.
    detachment : float
        Tranche detachment point.

    Returns
    -------
    float
        Tranche loss as fraction of tranche notional.
    """
    tranche_width = detachment - attachment
    if tranche_width <= 0:
        raise ValueError("Detachment must exceed attachment")
    raw_loss = np.clip(portfolio_loss - attachment, 0.0, tranche_width)
    return float(raw_loss / tranche_width)


def tranche_loss_vectorized(
    portfolio_losses: np.ndarray,
    attachment: float,
    detachment: float,
) -> np.ndarray:
    """
    Vectorized tranche loss computation.

    Parameters
    ----------
    portfolio_losses : np.ndarray
        Array of portfolio loss fractions.
    attachment : float
    detachment : float

    Returns
    -------
    np.ndarray
        Array of tranche loss fractions.
    """
    tranche_width = detachment - attachment
    raw_loss = np.clip(portfolio_losses - attachment, 0.0, tranche_width)
    return raw_loss / tranche_width


def price_tranche_from_paths(
    default_times: np.ndarray,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    attachment: float,
    detachment: float,
    maturity: float,
    discount_fn,
    premium_freq: float = PREMIUM_FREQ,
    running_spread: float = None,
) -> Dict[str, float]:
    """
    Price a single tranche from simulated default times.

    Parameters
    ----------
    default_times : np.ndarray
        Shape (n_paths, n_names). Default times in years (inf = no default).
    recoveries : np.ndarray
        Shape (n_names,). Recovery rates per name.
    notionals : np.ndarray
        Shape (n_names,). Notional weights per name (sum to 1).
    attachment : float
        Tranche attachment point.
    detachment : float
        Tranche detachment point.
    maturity : float
        Tranche maturity in years.
    discount_fn : callable
        Function T -> discount factor P(T).
    premium_freq : float
        Premium payment frequency in years.
    running_spread : float or None
        If provided, compute PV of premium leg at this spread.

    Returns
    -------
    dict
        Keys: 'protection_leg_pv', 'premium_leg_annuity', 'fair_spread',
              'upfront_pv' (if running_spread provided).
    """
    n_paths, n_names = default_times.shape
    tranche_width = detachment - attachment

    # Payment schedule
    pay_dates = generate_payment_schedule(maturity, premium_freq)

    # Protection leg: E[sum_i (1-R_i) * notional_i * 1(tau_i <= T) * P(tau_i)
    #                   * tranche_loss_contribution]
    # Approximate: integrate protection leg as sum over default events

    protection_pvs = np.zeros(n_paths)
    premium_annuities = np.zeros(n_paths)

    for path_idx in range(n_paths):
        tau = default_times[path_idx]  # (n_names,)

        # Build portfolio loss path at each payment date
        # Loss at time t = sum_i (1-R_i) * notional_i * 1(tau_i <= t)
        loss_at_maturity = np.sum(
            (1.0 - recoveries) * notionals * (tau <= maturity)
        )

        # Protection leg: sum over defaults within [0, T]
        # For each defaulted name, contribution to protection leg
        prot_pv = 0.0
        for i in range(n_names):
            if tau[i] <= maturity:
                lgd_i = (1.0 - recoveries[i]) * notionals[i]
                # Portfolio loss just before and after default i
                # Approximate: compute tranche loss increment
                loss_before = np.sum(
                    (1.0 - recoveries) * notionals * (tau < tau[i])
                )
                loss_after = loss_before + lgd_i
                tl_before = tranche_loss(loss_before, attachment, detachment)
                tl_after = tranche_loss(loss_after, attachment, detachment)
                delta_tl = tl_after - tl_before
                prot_pv += delta_tl * tranche_width * discount_fn(tau[i])

        protection_pvs[path_idx] = prot_pv

        # Premium leg annuity: sum over payment dates of P(t) * surviving tranche notional
        prem_ann = 0.0
        t_prev = 0.0
        for t_pay in pay_dates:
            # Tranche surviving notional at t_pay
            loss_t = np.sum(
                (1.0 - recoveries) * notionals * (tau <= t_pay)
            )
            tl_t = tranche_loss(loss_t, attachment, detachment)
            surviving_notional = (1.0 - tl_t) * tranche_width
            dt = t_pay - t_prev
            prem_ann += discount_fn(t_pay) * surviving_notional * dt
            t_prev = t_pay

        premium_annuities[path_idx] = prem_ann

    mean_prot = float(np.mean(protection_pvs))
    mean_ann = float(np.mean(premium_annuities))

    fair_spread = mean_prot / mean_ann if mean_ann > 1e-12 else 0.0

    result = {
        "protection_leg_pv": mean_prot,
        "premium_leg_annuity": mean_ann,
        "fair_spread": fair_spread,
        "protection_leg_std": float(np.std(protection_pvs) / np.sqrt(n_paths)),
        "premium_leg_std": float(np.std(premium_annuities) / np.sqrt(n_paths)),
    }

    if running_spread is not None:
        result["upfront_pv"] = mean_prot - running_spread * mean_ann

    return result
