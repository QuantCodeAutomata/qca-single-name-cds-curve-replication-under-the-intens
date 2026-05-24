"""
exp_2_tranche_smile.py
======================
Experiment 2: 5Y index tranche smile calibration — one-gamma vs two-gamma
Intensity Gamma specifications.

Replicates the paper's central cross-sectional calibration result on a same-date
5-year credit index tranche smile.

Methodology:
  - Bootstrap single-name survival curves from CDS spreads.
  - Generate synthetic market tranche prices (base correlations).
  - Calibrate 1-gamma and 2-gamma Intensity Gamma models to tranche prices.
  - Compare model-implied base-correlation smiles to market smiles.

Assumptions logged:
  - Pricing date: 2024-01-15 (synthetic)
  - Recovery: 40% flat, Discount: flat 5%
  - Tranche detachments: 3%, 6%, 9%, 12%, 22% (CDX standard)
  - Market base correlations: synthetic, upward-sloping smile
  - Outer optimizer: Nelder-Mead (Downhill Simplex as per paper)
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import json
import time
from scipy.optimize import minimize

from src.data_loader import load_all_data, CDS_PILLARS, FLAT_RATE
from src.cds_bootstrap import bootstrap_all_names
from src.intensity_gamma import MultiGammaParams, model_survival_at_pillars
from src.calibrate_single_name import calibrate_all_names
from src.portfolio_loss_mc import (
    price_all_tranches_mc,
    compute_expected_tranche_losses_mc,
)
from src.gaussian_bc import (
    compute_base_correlation_smile,
    implied_base_correlation,
)
from src.market_conventions import CDX_ATTACHMENTS, CDX_DETACHMENTS, CDX_TRANCHE_NAMES


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

MATURITY = 5.0
N_PATHS_CALIB = 2000   # Paths for calibration (fast)
N_PATHS_FINAL = 5000   # Paths for final pricing


def generate_synthetic_market_smile(
    default_probs: np.ndarray,
    lgds: np.ndarray,
    notionals: np.ndarray,
    attachments: list,
    detachments: list,
    target_base_corrs: np.ndarray,
) -> np.ndarray:
    """
    Generate synthetic market ETLs from target base correlations.

    Parameters
    ----------
    default_probs : np.ndarray
        Default probabilities at 5Y.
    lgds : np.ndarray
    notionals : np.ndarray
    attachments : list
    detachments : list
    target_base_corrs : np.ndarray
        Target base correlations (upward-sloping smile).

    Returns
    -------
    np.ndarray
        Market expected tranche losses.
    """
    from src.gaussian_bc import expected_tranche_loss_gaussian

    n_tranches = len(attachments)
    market_etls = np.zeros(n_tranches)

    for k in range(n_tranches):
        market_etls[k] = expected_tranche_loss_gaussian(
            default_probs, lgds, notionals,
            attachments[k], detachments[k],
            target_base_corrs[k],
            n_factor_points=80,
        )

    return market_etls


def calibration_objective(
    log_params: np.ndarray,
    n_components: int,
    survival_curves: dict,
    pillars: list,
    market_etls: np.ndarray,
    attachments: list,
    detachments: list,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    n_paths: int,
    seed: int,
) -> float:
    """
    Outer-loop calibration objective: weighted sum of squared ETL errors.

    Parameters
    ----------
    log_params : np.ndarray
        Log-transformed parameters [log(gamma_1), log(lambda_1), ...].
    n_components : int
        Number of gamma components.
    survival_curves : dict
    pillars : list
    market_etls : np.ndarray
    attachments : list
    detachments : list
    recoveries : np.ndarray
    notionals : np.ndarray
    n_paths : int
    seed : int

    Returns
    -------
    float
        Objective value.
    """
    # Decode parameters
    gammas = np.exp(log_params[:n_components])
    lambdas = np.exp(log_params[n_components:2*n_components])

    # Enforce reasonable bounds
    gammas = np.clip(gammas, 0.01, 10.0)
    lambdas = np.clip(lambdas, 0.01, 20.0)

    try:
        params = MultiGammaParams(a=1.0, gammas=gammas.tolist(), lambdas=lambdas.tolist())

        # Inner calibration
        calibrated = calibrate_all_names(
            survival_curves=survival_curves,
            pillars=pillars,
            params=params,
        )

        if len(calibrated) < len(survival_curves) * 0.8:
            return 1e6

        c_curves = np.array([calibrated[name] for name in sorted(calibrated.keys())])

        # Price tranches
        model_etls = compute_expected_tranche_losses_mc(
            c_curves=c_curves,
            params=params,
            recoveries=recoveries,
            notionals=notionals,
            pillars=pillars,
            maturity=MATURITY,
            attachments=attachments,
            detachments=detachments,
            n_paths=n_paths,
            seed=seed,
        )

        # Weighted squared error (weight senior tranches more)
        weights = np.array([3.0, 2.0, 1.5, 1.0, 1.0])
        errors = (model_etls - market_etls) ** 2
        obj = float(np.sum(weights * errors))
        return obj

    except Exception as e:
        return 1e6


def run_exp2(
    n_names: int = 50,  # Use smaller portfolio for speed
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run Experiment 2: 5Y tranche smile calibration.

    Parameters
    ----------
    n_names : int
        Number of names (use smaller for speed).
    seed : int
    verbose : bool

    Returns
    -------
    dict
        Experiment results.
    """
    print("=" * 70)
    print("EXP 2: 5Y Tranche Smile Calibration — 1-Gamma vs 2-Gamma")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1-3: Load data and bootstrap survival curves
    # -----------------------------------------------------------------------
    print(f"\n[Step 1-3] Loading data and bootstrapping ({n_names} names)...")
    data = load_all_data(n_names=n_names, seed=seed)
    cds_spreads = data["cds_spreads"]
    pillars = data["pillars"]
    recovery = data["recovery_rate"]
    flat_rate = data["flat_rate"]

    survival_curves = bootstrap_all_names(
        cds_spreads_df=cds_spreads,
        pillars=pillars,
        flat_rate=flat_rate,
        recovery=recovery,
    )
    print(f"  Bootstrapped {len(survival_curves)} names")

    # Portfolio arrays
    names_sorted = sorted(survival_curves.keys())
    n_valid = len(names_sorted)
    recoveries = np.full(n_valid, recovery)
    notionals = np.ones(n_valid) / n_valid

    # Default probabilities at 5Y
    default_probs_5y = np.array([
        1.0 - survival_curves[name][-2]  # 5Y is index -2 (pillars: 1,3,5,10)
        if len(pillars) > 2 else 1.0 - survival_curves[name][-1]
        for name in names_sorted
    ])
    lgds = 1.0 - recoveries

    # -----------------------------------------------------------------------
    # Step 4: Generate synthetic market smile
    # -----------------------------------------------------------------------
    print("\n[Step 4] Generating synthetic market base-correlation smile...")
    # Upward-sloping smile typical of investment-grade CDX
    target_base_corrs = np.array([0.15, 0.25, 0.35, 0.45, 0.60])

    market_etls = generate_synthetic_market_smile(
        default_probs=default_probs_5y,
        lgds=lgds,
        notionals=notionals,
        attachments=CDX_ATTACHMENTS,
        detachments=CDX_DETACHMENTS,
        target_base_corrs=target_base_corrs,
    )
    print(f"  Market ETLs: {market_etls}")
    print(f"  Target base corrs: {target_base_corrs}")

    # -----------------------------------------------------------------------
    # Step 5-8: Calibrate 1-gamma and 2-gamma models
    # -----------------------------------------------------------------------
    results = {}

    for spec_name, n_components, x0 in [
        ("1-gamma", 1, np.log([0.5, 1.0])),
        ("2-gamma", 2, np.log([0.3, 0.2, 0.8, 2.0])),
    ]:
        print(f"\n[Step 5-8] Calibrating {spec_name} model...")
        t0 = time.time()

        # Outer optimization using Nelder-Mead (Downhill Simplex as per paper)
        opt_result = minimize(
            calibration_objective,
            x0=x0,
            args=(
                n_components,
                survival_curves,
                pillars,
                market_etls,
                CDX_ATTACHMENTS,
                CDX_DETACHMENTS,
                recoveries,
                notionals,
                N_PATHS_CALIB,
                seed,
            ),
            method="Nelder-Mead",
            options={
                "maxiter": 100,
                "xatol": 1e-3,
                "fatol": 1e-4,
                "disp": verbose,
            },
        )

        t_opt = time.time() - t0
        print(f"  Optimization: {opt_result.message} in {t_opt:.1f}s")

        # Decode optimal parameters
        log_params_opt = opt_result.x
        gammas_opt = np.exp(log_params_opt[:n_components])
        lambdas_opt = np.exp(log_params_opt[n_components:2*n_components])
        params_opt = MultiGammaParams(
            a=1.0,
            gammas=gammas_opt.tolist(),
            lambdas=lambdas_opt.tolist(),
        )
        print(f"  Optimal params: {params_opt}")

        # Final calibration with optimal parameters
        calibrated = calibrate_all_names(
            survival_curves=survival_curves,
            pillars=pillars,
            params=params_opt,
        )
        c_curves = np.array([calibrated[name] for name in names_sorted if name in calibrated])
        n_calib = len(c_curves)

        # Final pricing with more paths
        print(f"  Final pricing with {N_PATHS_FINAL} paths...")
        model_etls = compute_expected_tranche_losses_mc(
            c_curves=c_curves,
            params=params_opt,
            recoveries=recoveries[:n_calib],
            notionals=np.ones(n_calib) / n_calib,
            pillars=pillars,
            maturity=MATURITY,
            attachments=CDX_ATTACHMENTS,
            detachments=CDX_DETACHMENTS,
            n_paths=N_PATHS_FINAL,
            seed=seed + 1,
        )

        # Convert to implied base correlations
        model_base_corrs = compute_base_correlation_smile(
            tranche_etls=model_etls.tolist(),
            default_probs_T=default_probs_5y[:n_calib],
            lgds=lgds[:n_calib],
            notionals=np.ones(n_calib) / n_calib,
            attachments=CDX_ATTACHMENTS,
            detachments=CDX_DETACHMENTS,
            n_factor_points=80,
        )

        # Compute errors
        etl_errors = model_etls - market_etls
        bc_errors = model_base_corrs - target_base_corrs

        print(f"  ETL errors: {etl_errors}")
        print(f"  BC errors:  {bc_errors}")

        results[spec_name] = {
            "params": str(params_opt),
            "gammas": gammas_opt.tolist(),
            "lambdas": lambdas_opt.tolist(),
            "market_etls": market_etls.tolist(),
            "model_etls": model_etls.tolist(),
            "market_base_corrs": target_base_corrs.tolist(),
            "model_base_corrs": model_base_corrs.tolist(),
            "etl_errors": etl_errors.tolist(),
            "bc_errors": bc_errors.tolist(),
            "rmse_etl": float(np.sqrt(np.mean(etl_errors**2))),
            "rmse_bc": float(np.sqrt(np.mean(bc_errors**2))),
            "opt_result": opt_result.message,
            "opt_time_s": t_opt,
        }

    # -----------------------------------------------------------------------
    # Step 9-11: Plot and report
    # -----------------------------------------------------------------------
    _plot_smile_comparison(results, CDX_DETACHMENTS, target_base_corrs)
    _plot_etl_comparison(results, CDX_DETACHMENTS, market_etls)
    _save_results_exp2(results)

    print("\n[Done] Experiment 2 complete. Results saved to results/")
    return results


def _plot_smile_comparison(
    results: dict,
    detachments: list,
    market_base_corrs: np.ndarray,
) -> None:
    """Plot market vs model base-correlation smiles."""
    fig, ax = plt.subplots(figsize=(10, 6))

    det_pct = [d * 100 for d in detachments]

    ax.plot(det_pct, market_base_corrs * 100, "ko-", linewidth=2,
            markersize=8, label="Market (target)", zorder=5)

    colors = {"1-gamma": "blue", "2-gamma": "red"}
    for spec_name, res in results.items():
        bc = np.array(res["model_base_corrs"])
        ax.plot(det_pct, bc * 100, "s--", color=colors[spec_name],
                linewidth=1.5, markersize=6, label=f"Model ({spec_name})")

    ax.set_xlabel("Detachment Point (%)")
    ax.set_ylabel("Implied Base Correlation (%)")
    ax.set_title("5Y CDX Tranche Smile: Market vs Intensity Gamma Models")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(det_pct)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_smile_comparison.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp2_smile_comparison.png")


def _plot_etl_comparison(
    results: dict,
    detachments: list,
    market_etls: np.ndarray,
) -> None:
    """Plot market vs model expected tranche losses."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    det_pct = [d * 100 for d in detachments]

    for ax_idx, (spec_name, res) in enumerate(results.items()):
        ax = axes[ax_idx]
        model_etls = np.array(res["model_etls"])

        x = np.arange(len(detachments))
        width = 0.35
        ax.bar(x - width/2, market_etls * 100, width, label="Market", alpha=0.7)
        ax.bar(x + width/2, model_etls * 100, width, label=f"Model ({spec_name})", alpha=0.7)

        ax.set_xlabel("Tranche")
        ax.set_ylabel("Expected Tranche Loss (%)")
        ax.set_title(f"ETL Comparison — {spec_name}")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{d*100:.0f}%" for d in detachments])
        ax.legend()
        ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp2_etl_comparison.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp2_etl_comparison.png")


def _save_results_exp2(results: dict) -> None:
    """Save experiment 2 results."""
    # Summary table
    rows = []
    for spec_name, res in results.items():
        for k, det in enumerate(CDX_DETACHMENTS):
            rows.append({
                "spec": spec_name,
                "detachment": det,
                "market_etl": res["market_etls"][k],
                "model_etl": res["model_etls"][k],
                "market_bc": res["market_base_corrs"][k],
                "model_bc": res["model_base_corrs"][k],
                "etl_error": res["etl_errors"][k],
                "bc_error": res["bc_errors"][k],
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "exp2_smile_results.csv"), index=False)
    print("  Saved: results/exp2_smile_results.csv")

    # Summary JSON
    summary = {
        spec: {k: v for k, v in res.items() if not isinstance(v, list) or len(v) < 20}
        for spec, res in results.items()
    }
    with open(os.path.join(RESULTS_DIR, "exp2_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("  Saved: results/exp2_summary.json")


if __name__ == "__main__":
    results = run_exp2(n_names=50, seed=42, verbose=True)
