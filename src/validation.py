"""
validation.py
=============
Numerical validation checks for the Intensity Gamma single-name calibration.

Checks performed:
  (a) Survival mismatch at all CDS pillars
  (b) Positivity of c_i,k
  (c) Monotonicity of bootstrapped survival curves
  (d) Sensitivity of c_i,k to small perturbations in gamma parameters
  (e) Scaling invariance check

Custom implementation — Context7 confirmed no library equivalent.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from typing import Dict, List, Tuple

from src.intensity_gamma import (
    MultiGammaParams,
    model_survival_at_pillars,
    check_scale_invariance,
)
from src.calibrate_single_name import calibrate_name, compute_calibration_errors


def check_survival_mismatch(
    survival_curves: Dict[str, np.ndarray],
    calibrated_intensities: Dict[str, np.ndarray],
    pillars: List[float],
    params: MultiGammaParams,
    tol: float = 1e-8,
) -> Dict[str, float]:
    """
    Check (a): survival mismatch at all CDS pillars.

    Parameters
    ----------
    survival_curves : dict
        Market survival probabilities per name.
    calibrated_intensities : dict
        Calibrated intensities per name.
    pillars : list of float
    params : MultiGammaParams
    tol : float
        Acceptable mismatch tolerance.

    Returns
    -------
    dict
        Maps name -> max absolute error across pillars.
    """
    errors = {}
    for name in calibrated_intensities:
        q_mkt = survival_curves[name]
        c_curve = calibrated_intensities[name]
        q_model = model_survival_at_pillars(c_curve, pillars, params)
        max_err = float(np.max(np.abs(q_model - q_mkt)))
        errors[name] = max_err

    n_pass = sum(1 for e in errors.values() if e < tol)
    print(f"[Check a] Survival mismatch: {n_pass}/{len(errors)} names pass "
          f"(tol={tol:.1e}), max error = {max(errors.values()):.2e}")
    return errors


def check_positivity(
    calibrated_intensities: Dict[str, np.ndarray],
    tol: float = -1e-10,
) -> Dict[str, bool]:
    """
    Check (b): positivity of c_i,k.

    Parameters
    ----------
    calibrated_intensities : dict
        Calibrated intensities per name.
    tol : float
        Minimum acceptable value (slightly negative for numerical tolerance).

    Returns
    -------
    dict
        Maps name -> True if all intensities are non-negative.
    """
    results = {}
    for name, c_curve in calibrated_intensities.items():
        results[name] = bool(np.all(c_curve >= tol))

    n_pass = sum(results.values())
    print(f"[Check b] Positivity: {n_pass}/{len(results)} names have c_i,k >= 0")
    return results


def check_monotonicity(
    survival_curves: Dict[str, np.ndarray],
) -> Dict[str, bool]:
    """
    Check (c): monotonicity of bootstrapped survival curves.

    Parameters
    ----------
    survival_curves : dict
        Market survival probabilities per name.

    Returns
    -------
    dict
        Maps name -> True if survival is strictly decreasing.
    """
    results = {}
    for name, q_vals in survival_curves.items():
        results[name] = bool(np.all(np.diff(q_vals) < 0))

    n_pass = sum(results.values())
    print(f"[Check c] Monotonicity: {n_pass}/{len(results)} names have "
          f"strictly decreasing survival curves")
    return results


def check_parameter_sensitivity(
    survival_curves: Dict[str, np.ndarray],
    pillars: List[float],
    params: MultiGammaParams,
    perturbation: float = 0.01,
    n_sample: int = 10,
) -> pd.DataFrame:
    """
    Check (d): sensitivity of c_i,k to small perturbations in gamma parameters.

    Perturbs each gamma_j and lambda_j by ±perturbation and measures
    the change in calibrated intensities.

    Parameters
    ----------
    survival_curves : dict
        Market survival probabilities per name.
    pillars : list of float
    params : MultiGammaParams
    perturbation : float
        Relative perturbation size.
    n_sample : int
        Number of names to sample for sensitivity analysis.

    Returns
    -------
    pd.DataFrame
        Sensitivity statistics per parameter.
    """
    from src.calibrate_single_name import calibrate_name

    # Sample a subset of names
    names = list(survival_curves.keys())[:n_sample]

    # Baseline calibration
    baseline = {
        name: calibrate_name(survival_curves[name], pillars, params)
        for name in names
    }

    records = []
    n_components = params.n_components

    for j in range(n_components):
        for param_name, attr, idx in [
            (f"gamma_{j+1}", "gammas", j),
            (f"lambda_{j+1}", "lambdas", j),
        ]:
            # Perturb up
            gammas_up = params.gammas.copy()
            lambdas_up = params.lambdas.copy()
            if attr == "gammas":
                gammas_up[idx] *= (1 + perturbation)
            else:
                lambdas_up[idx] *= (1 + perturbation)

            params_up = MultiGammaParams(
                a=params.a,
                gammas=gammas_up.tolist(),
                lambdas=lambdas_up.tolist(),
            )

            # Perturb down
            gammas_dn = params.gammas.copy()
            lambdas_dn = params.lambdas.copy()
            if attr == "gammas":
                gammas_dn[idx] *= (1 - perturbation)
            else:
                lambdas_dn[idx] *= (1 - perturbation)

            params_dn = MultiGammaParams(
                a=params.a,
                gammas=gammas_dn.tolist(),
                lambdas=lambdas_dn.tolist(),
            )

            diffs_up = []
            diffs_dn = []
            for name in names:
                c_up = calibrate_name(survival_curves[name], pillars, params_up)
                c_dn = calibrate_name(survival_curves[name], pillars, params_dn)
                c_base = baseline[name]
                diffs_up.append(np.mean(np.abs(c_up - c_base) / (c_base + 1e-10)))
                diffs_dn.append(np.mean(np.abs(c_dn - c_base) / (c_base + 1e-10)))

            records.append({
                "parameter": param_name,
                "perturbation": perturbation,
                "mean_rel_change_up": np.mean(diffs_up),
                "mean_rel_change_dn": np.mean(diffs_dn),
            })

    df = pd.DataFrame(records)
    print(f"[Check d] Parameter sensitivity (perturbation={perturbation:.1%}):")
    print(df.to_string(index=False))
    return df


def check_scaling_invariance(
    survival_curves: Dict[str, np.ndarray],
    pillars: List[float],
    params: MultiGammaParams,
    scales: List[float] = None,
    tol: float = 1e-8,
    n_sample: int = 5,
) -> pd.DataFrame:
    """
    Check (e): scaling invariance.

    Verifies that rescaling (a, lambda_j, c_i) consistently leaves
    survival probabilities unchanged.

    Parameters
    ----------
    survival_curves : dict
    pillars : list of float
    params : MultiGammaParams
    scales : list of float
        Scale factors to test.
    tol : float
        Acceptable mismatch tolerance.
    n_sample : int
        Number of names to test.

    Returns
    -------
    pd.DataFrame
        Results per scale factor.
    """
    from src.calibrate_single_name import calibrate_name

    if scales is None:
        scales = [0.5, 2.0, 5.0, 10.0]

    names = list(survival_curves.keys())[:n_sample]
    records = []

    for name in names:
        c_base = calibrate_name(survival_curves[name], pillars, params)

        for scale in scales:
            q_orig, q_scaled = check_scale_invariance(c_base, pillars, params, scale)
            max_diff = float(np.max(np.abs(q_orig - q_scaled)))
            records.append({
                "name": name,
                "scale": scale,
                "max_survival_diff": max_diff,
                "pass": max_diff < tol,
            })

    df = pd.DataFrame(records)
    n_pass = df["pass"].sum()
    print(f"[Check e] Scaling invariance: {n_pass}/{len(df)} tests pass (tol={tol:.1e})")
    return df


def run_all_validation_checks(
    survival_curves: Dict[str, np.ndarray],
    calibrated_intensities: Dict[str, np.ndarray],
    pillars: List[float],
    params: MultiGammaParams,
) -> Dict:
    """
    Run all validation checks and return a summary dictionary.

    Parameters
    ----------
    survival_curves : dict
    calibrated_intensities : dict
    pillars : list of float
    params : MultiGammaParams

    Returns
    -------
    dict
        Summary of all validation results.
    """
    print("=" * 60)
    print("Running Intensity Gamma Validation Checks")
    print("=" * 60)

    mismatch = check_survival_mismatch(
        survival_curves, calibrated_intensities, pillars, params
    )
    positivity = check_positivity(calibrated_intensities)
    monotonicity = check_monotonicity(survival_curves)
    sensitivity = check_parameter_sensitivity(
        survival_curves, pillars, params, n_sample=min(10, len(survival_curves))
    )
    scaling = check_scaling_invariance(
        survival_curves, pillars, params, n_sample=min(5, len(survival_curves))
    )

    summary = {
        "max_survival_mismatch": max(mismatch.values()) if mismatch else np.nan,
        "mean_survival_mismatch": np.mean(list(mismatch.values())) if mismatch else np.nan,
        "positivity_pass_rate": np.mean(list(positivity.values())),
        "monotonicity_pass_rate": np.mean(list(monotonicity.values())),
        "sensitivity_df": sensitivity,
        "scaling_df": scaling,
        "scaling_pass_rate": scaling["pass"].mean() if len(scaling) > 0 else np.nan,
    }

    print("\n[Summary]")
    print(f"  Max survival mismatch:  {summary['max_survival_mismatch']:.2e}")
    print(f"  Mean survival mismatch: {summary['mean_survival_mismatch']:.2e}")
    print(f"  Positivity pass rate:   {summary['positivity_pass_rate']:.1%}")
    print(f"  Monotonicity pass rate: {summary['monotonicity_pass_rate']:.1%}")
    print(f"  Scaling pass rate:      {summary['scaling_pass_rate']:.1%}")
    print("=" * 60)

    return summary
