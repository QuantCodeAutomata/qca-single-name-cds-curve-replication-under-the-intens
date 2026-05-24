"""
intensity_gamma.py
==================
Implements the Intensity Gamma single-name survival model.

The common business-time process is:
    I_t = a*t + sum_{j=1}^n G_t^(j)

where G_t^(j) is a gamma process with increment law:
    G_{t+s}^(j) - G_s^(j) ~ Gamma(gamma_j * t, lambda_j)
    (shape = gamma_j * t, rate = lambda_j)

For a piecewise-constant business-time intensity c on interval [T_{k-1}, T_k]
with Delta = T_k - T_{k-1}, the interval survival probability is:

    E[exp(-c * (I_{T_k} - I_{T_{k-1}}))]
        = exp(-a * c * Delta) * prod_j (1 + c/lambda_j)^(-gamma_j * Delta)

This follows from the Laplace transform of the gamma increment:
    E[exp(-s * G_Delta^(j))] = (1 + s/lambda_j)^(-gamma_j * Delta)

and independence of the drift and gamma components.

Reference: Joshi & Stacey, "Intensity Gamma: A New Approach to Pricing
Portfolio Credit Derivatives" (2006).

Custom implementation — Context7 confirmed no library equivalent exists.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple, Optional


class MultiGammaParams:
    """
    Container for the common business-time process parameters.

    Parameters
    ----------
    a : float
        Drift coefficient (set to 1.0 by scale-redundancy normalization).
    gammas : list of float
        Shape parameters gamma_j > 0 for each gamma component.
    lambdas : list of float
        Rate parameters lambda_j > 0 for each gamma component.
    """

    def __init__(
        self,
        a: float,
        gammas: List[float],
        lambdas: List[float],
    ) -> None:
        assert a > 0, "Drift a must be positive"
        assert len(gammas) == len(lambdas), "gammas and lambdas must have same length"
        assert all(g > 0 for g in gammas), "All gamma_j must be positive"
        assert all(l > 0 for l in lambdas), "All lambda_j must be positive"

        self.a = float(a)
        self.gammas = np.array(gammas, dtype=float)
        self.lambdas = np.array(lambdas, dtype=float)
        self.n_components = len(gammas)

    def __repr__(self) -> str:
        return (
            f"MultiGammaParams(a={self.a}, "
            f"gammas={self.gammas.tolist()}, "
            f"lambdas={self.lambdas.tolist()})"
        )


def interval_survival(
    c: float,
    delta: float,
    params: MultiGammaParams,
) -> float:
    """
    Compute the interval survival probability for a single name on one
    CDS interval under the Intensity Gamma model.

    Formula (paper Eq., model-consistent drift):
        p(c; Delta) = exp(-a * c * Delta) * prod_j (1 + c/lambda_j)^(-gamma_j * Delta)

    Parameters
    ----------
    c : float
        Business-time intensity (must be >= 0).
    delta : float
        Interval length in calendar years (T_k - T_{k-1}).
    params : MultiGammaParams
        Common business-time process parameters.

    Returns
    -------
    float
        Interval survival probability in [0, 1].
    """
    if c < 0:
        raise ValueError(f"Intensity c must be non-negative, got {c}")
    if delta <= 0:
        raise ValueError(f"Interval delta must be positive, got {delta}")

    # Drift contribution: exp(-a * c * Delta)
    drift_term = np.exp(-params.a * c * delta)

    # Gamma contribution: prod_j (1 + c/lambda_j)^(-gamma_j * Delta)
    gamma_term = np.prod(
        (1.0 + c / params.lambdas) ** (-params.gammas * delta)
    )

    return float(drift_term * gamma_term)


def interval_survival_log(
    c: float,
    delta: float,
    params: MultiGammaParams,
) -> float:
    """
    Log of the interval survival probability (numerically more stable).

    Parameters
    ----------
    c : float
        Business-time intensity (>= 0).
    delta : float
        Interval length in years.
    params : MultiGammaParams

    Returns
    -------
    float
        log p(c; Delta).
    """
    if c < 0:
        raise ValueError(f"Intensity c must be non-negative, got {c}")
    if delta <= 0:
        raise ValueError(f"Interval delta must be positive, got {delta}")

    log_drift = -params.a * c * delta
    log_gamma = np.sum(-params.gammas * delta * np.log1p(c / params.lambdas))
    return float(log_drift + log_gamma)


def interval_survival_deriv(
    c: float,
    delta: float,
    params: MultiGammaParams,
) -> float:
    """
    Derivative of interval survival probability with respect to c.

    d/dc p(c; Delta) = p(c; Delta) * d/dc log p(c; Delta)

    d/dc log p = -a * Delta - Delta * sum_j gamma_j / (lambda_j + c)

    Parameters
    ----------
    c : float
        Business-time intensity (>= 0).
    delta : float
        Interval length in years.
    params : MultiGammaParams

    Returns
    -------
    float
        dp/dc at the given c.
    """
    p = interval_survival(c, delta, params)
    d_log_p = -params.a * delta - delta * np.sum(
        params.gammas / (params.lambdas + c)
    )
    return float(p * d_log_p)


def full_survival_probability(
    T: float,
    c_curve: np.ndarray,
    pillars: List[float],
    params: MultiGammaParams,
) -> float:
    """
    Compute the model-implied survival probability Q(T) by multiplying
    interval survival probabilities up to maturity T.

    Parameters
    ----------
    T : float
        Target maturity in years.
    c_curve : np.ndarray
        Piecewise-constant intensities c_k for each interval.
    pillars : list of float
        CDS pillar maturities (sorted ascending).
    params : MultiGammaParams

    Returns
    -------
    float
        Model-implied survival probability Q(T).
    """
    pillars_arr = np.array(pillars)
    assert len(c_curve) == len(pillars_arr), \
        "c_curve must have same length as pillars"

    Q = 1.0
    T_prev = 0.0

    for k, T_k in enumerate(pillars_arr):
        if T <= T_prev:
            break
        T_end = min(T, T_k)
        delta = T_end - T_prev
        Q *= interval_survival(c_curve[k], delta, params)
        T_prev = T_k
        if T <= T_k:
            break

    return float(Q)


def model_survival_at_pillars(
    c_curve: np.ndarray,
    pillars: List[float],
    params: MultiGammaParams,
) -> np.ndarray:
    """
    Compute model-implied survival probabilities at all CDS pillar dates.

    Parameters
    ----------
    c_curve : np.ndarray
        Piecewise-constant intensities for each interval.
    pillars : list of float
        CDS pillar maturities.
    params : MultiGammaParams

    Returns
    -------
    np.ndarray
        Array of survival probabilities Q(T_k) at each pillar.
    """
    n = len(pillars)
    Q = np.zeros(n)
    Q_prev = 1.0
    T_prev = 0.0

    for k in range(n):
        T_k = pillars[k]
        delta = T_k - T_prev
        Q[k] = Q_prev * interval_survival(c_curve[k], delta, params)
        Q_prev = Q[k]
        T_prev = T_k

    return Q


def check_scale_invariance(
    c_curve: np.ndarray,
    pillars: List[float],
    params: MultiGammaParams,
    scale: float = 2.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Verify scale redundancy: rescaling (a, lambda_j, c_i) by the same
    factor leaves survival probabilities unchanged.

    Rescaled parameters: a' = a*s, lambda_j' = lambda_j*s, c_i' = c_i/s
    (or equivalently a' = a/s, lambda_j' = lambda_j/s, c_i' = c_i*s)

    Parameters
    ----------
    c_curve : np.ndarray
        Original piecewise-constant intensities.
    pillars : list of float
        CDS pillar maturities.
    params : MultiGammaParams
        Original parameters.
    scale : float
        Scaling factor s.

    Returns
    -------
    q_original : np.ndarray
        Survival probabilities under original parameters.
    q_scaled : np.ndarray
        Survival probabilities under rescaled parameters.
    """
    # Scale invariance: rescale a -> a/s, lambda_j -> lambda_j*s, c_i -> c_i*s
    # Verification: p(c*s; delta; a/s, gamma_j, lambda_j*s)
    #   = exp(-(a/s)*(c*s)*delta) * prod_j (1 + (c*s)/(lambda_j*s))^(-gamma_j*delta)
    #   = exp(-a*c*delta) * prod_j (1 + c/lambda_j)^(-gamma_j*delta)
    #   = p(c; delta; a, gamma_j, lambda_j)  ✓
    params_scaled = MultiGammaParams(
        a=params.a / scale,
        gammas=params.gammas.tolist(),
        lambdas=(params.lambdas * scale).tolist(),
    )
    c_scaled = c_curve * scale

    q_original = model_survival_at_pillars(c_curve, pillars, params)
    q_scaled = model_survival_at_pillars(c_scaled, pillars, params_scaled)

    return q_original, q_scaled
