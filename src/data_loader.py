"""
data_loader.py
==============
Ingest or generate CDS market data for the Intensity Gamma replication.

Since exact historical CDX/iTraxx data are not publicly available via the
Massive API (which covers equity tickers), this module generates a realistic
synthetic cross-sectional CDS dataset calibrated to investment-grade credit
spreads typical of a pre-2008 CDX basket.

Assumptions logged (absent from the paper):
  - Pricing date: 2024-01-15 (synthetic)
  - Recovery rate: 40% flat for all names
  - Discount curve: flat 5% continuously compounded
  - Portfolio: 125-name synthetic CDX-like basket
  - CDS pillars: 1Y, 3Y, 5Y, 10Y
  - Spread range: 20–300 bps (investment-grade to high-yield mix)
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Constants / defaults
# ---------------------------------------------------------------------------
PRICING_DATE: str = "2024-01-15"
RECOVERY_RATE: float = 0.40          # deterministic flat recovery
FLAT_RATE: float = 0.05              # continuously compounded discount rate
CDS_PILLARS: List[float] = [1.0, 3.0, 5.0, 10.0]   # years
N_NAMES: int = 125
TRANCHE_DETACHMENTS: List[float] = [0.03, 0.06, 0.09, 0.12, 0.22]
TRANCHE_ATTACHMENTS: List[float] = [0.00, 0.03, 0.06, 0.09, 0.12]


def generate_synthetic_cds_spreads(
    n_names: int = N_NAMES,
    pillars: List[float] = CDS_PILLARS,
    seed: int = 42,
    spread_range_bps: Tuple[float, float] = (20.0, 300.0),
) -> pd.DataFrame:
    """
    Generate a synthetic cross-sectional CDS spread dataset.

    Spreads are drawn from a log-normal distribution to mimic the
    right-skewed distribution of investment-grade credit spreads.
    The term structure is upward-sloping with mild curvature.

    Parameters
    ----------
    n_names : int
        Number of reference names in the portfolio.
    pillars : list of float
        CDS maturity pillars in years.
    seed : int
        Random seed for reproducibility.
    spread_range_bps : tuple
        (min, max) spread range in basis points for the 5Y pillar.

    Returns
    -------
    pd.DataFrame
        DataFrame with columns ['name', 'pillar_Xy'] for each pillar,
        spreads in basis points.
    """
    rng = np.random.default_rng(seed)
    n_pillars = len(pillars)

    # 5Y spread as anchor — log-normal
    log_min = np.log(spread_range_bps[0])
    log_max = np.log(spread_range_bps[1])
    spread_5y = np.exp(rng.uniform(log_min, log_max, size=n_names))

    # Build term structure: upward slope with random curvature
    # Factor loadings relative to 5Y pillar
    pillar_5y_idx = pillars.index(5.0) if 5.0 in pillars else len(pillars) // 2
    spreads = np.zeros((n_names, n_pillars))
    for k, T in enumerate(pillars):
        # Slope factor: shorter maturities have lower spreads
        slope = 0.6 + 0.08 * T + rng.normal(0, 0.02, size=n_names)
        slope = np.clip(slope, 0.3, 1.5)
        spreads[:, k] = spread_5y * slope * (T / 5.0) ** 0.3

    # Ensure monotone term structure (upward sloping) by sorting
    spreads = np.sort(spreads, axis=1)

    names = [f"NAME_{i:03d}" for i in range(n_names)]
    cols = {f"spread_{int(T)}Y_bps": spreads[:, k] for k, T in enumerate(pillars)}
    df = pd.DataFrame({"name": names, **cols})
    return df


def load_portfolio_metadata(
    n_names: int = N_NAMES,
    recovery_rate: float = RECOVERY_RATE,
    notional: float = 1.0 / N_NAMES,
) -> pd.DataFrame:
    """
    Return portfolio metadata: name, recovery rate, notional weight.

    Parameters
    ----------
    n_names : int
        Number of names.
    recovery_rate : float
        Flat deterministic recovery rate for all names.
    notional : float
        Equal notional weight per name (default 1/125).

    Returns
    -------
    pd.DataFrame
        Columns: ['name', 'recovery', 'notional']
    """
    names = [f"NAME_{i:03d}" for i in range(n_names)]
    return pd.DataFrame({
        "name": names,
        "recovery": recovery_rate,
        "notional": notional,
    })


def discount_factor(T: float, rate: float = FLAT_RATE) -> float:
    """
    Compute deterministic discount factor P(T) = exp(-rate * T).

    Parameters
    ----------
    T : float
        Maturity in years.
    rate : float
        Continuously compounded flat rate.

    Returns
    -------
    float
        Discount factor.
    """
    return float(np.exp(-rate * T))


def discount_factors(
    maturities: List[float], rate: float = FLAT_RATE
) -> np.ndarray:
    """
    Vectorised discount factors for a list of maturities.

    Parameters
    ----------
    maturities : list of float
        Maturities in years.
    rate : float
        Continuously compounded flat rate.

    Returns
    -------
    np.ndarray
        Array of discount factors.
    """
    return np.exp(-rate * np.array(maturities))


def load_all_data(
    n_names: int = N_NAMES,
    pillars: List[float] = CDS_PILLARS,
    recovery_rate: float = RECOVERY_RATE,
    flat_rate: float = FLAT_RATE,
    seed: int = 42,
) -> Dict:
    """
    Load all required inputs for the Intensity Gamma experiments.

    Returns a dictionary with keys:
      - 'cds_spreads': DataFrame of CDS spreads in bps
      - 'portfolio': DataFrame of name metadata
      - 'pillars': list of CDS pillar maturities
      - 'discount_factors': array of P(T) at pillars
      - 'recovery_rate': float
      - 'flat_rate': float
      - 'pricing_date': str
      - 'n_names': int

    Parameters
    ----------
    n_names : int
    pillars : list of float
    recovery_rate : float
    flat_rate : float
    seed : int

    Returns
    -------
    dict
    """
    cds_spreads = generate_synthetic_cds_spreads(
        n_names=n_names, pillars=pillars, seed=seed
    )
    portfolio = load_portfolio_metadata(
        n_names=n_names, recovery_rate=recovery_rate
    )
    dfs = discount_factors(pillars, rate=flat_rate)

    return {
        "cds_spreads": cds_spreads,
        "portfolio": portfolio,
        "pillars": pillars,
        "discount_factors": dfs,
        "recovery_rate": recovery_rate,
        "flat_rate": flat_rate,
        "pricing_date": PRICING_DATE,
        "n_names": n_names,
    }
