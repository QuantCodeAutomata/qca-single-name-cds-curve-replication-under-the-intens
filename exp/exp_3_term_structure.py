"""
exp_3_term_structure.py
=======================
Experiment 3: Cross-maturity implied base-correlation term structure under
fixed 5Y Intensity Gamma parameters.

Replicates the paper's cross-maturity implication: after calibrating Intensity
Gamma dependence parameters to a 5Y tranche smile, the model implies lower
effective default correlation at longer maturities.

Methodology:
  - Use 5Y-calibrated parameters from Experiment 2 (or a fixed set).
  - Price tranches at 4Y, 5Y, 6Y, 7Y maturities.
  - Convert to implied base correlations.
  - Plot term structure of base-correlation smiles.

Expected outcome: implied base correlations decline with maturity.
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

from src.data_loader import load_all_data, CDS_PILLARS, FLAT_RATE
from src.cds_bootstrap import bootstrap_all_names
from src.intensity_gamma import MultiGammaParams, model_survival_at_pillars
from src.calibrate_single_name import calibrate_all_names
from src.portfolio_loss_mc import compute_expected_tranche_losses_mc
from src.gaussian_bc import compute_base_correlation_smile
from src.market_conventions import CDX_ATTACHMENTS, CDX_DETACHMENTS, CDX_TRANCHE_NAMES


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

TARGET_MATURITIES = [4.0, 5.0, 6.0, 7.0]
N_PATHS = 3000


def run_exp3(
    n_names: int = 50,
    seed: int = 42,
    verbose: bool = True,
    params_2g: MultiGammaParams = None,
) -> dict:
    """
    Run Experiment 3: Cross-maturity base-correlation term structure.

    Parameters
    ----------
    n_names : int
        Number of names.
    seed : int
    verbose : bool
    params_2g : MultiGammaParams, optional
        Fixed 5Y-calibrated parameters. If None, use default 2-gamma spec.

    Returns
    -------
    dict
        Results per maturity.
    """
    print("=" * 70)
    print("EXP 3: Cross-Maturity Base-Correlation Term Structure")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1-3: Load data and bootstrap
    # -----------------------------------------------------------------------
    print(f"\n[Step 1-3] Loading data ({n_names} names)...")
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

    names_sorted = sorted(survival_curves.keys())
    n_valid = len(names_sorted)
    recoveries = np.full(n_valid, recovery)
    notionals = np.ones(n_valid) / n_valid
    lgds = 1.0 - recoveries

    # -----------------------------------------------------------------------
    # Step 3: Fixed 5Y-calibrated parameters (theta_5Y)
    # -----------------------------------------------------------------------
    if params_2g is None:
        # Use a representative 2-gamma specification calibrated to 5Y smile
        # These are the fixed parameters from Exp 2 (or a reasonable default)
        params_2g = MultiGammaParams(
            a=1.0,
            gammas=[0.3, 0.2],
            lambdas=[0.8, 2.0],
        )
    print(f"\n[Step 3] Fixed 5Y parameters: {params_2g}")

    # -----------------------------------------------------------------------
    # Step 4-6: Price tranches at each maturity
    # -----------------------------------------------------------------------
    results = {}

    for T in TARGET_MATURITIES:
        print(f"\n[Step 4-6] Pricing at maturity T = {T}Y...")
        t0 = time.time()

        # Calibrate single-name curves up to T
        # Use same CDS term structure, evaluate up to T
        calibrated = calibrate_all_names(
            survival_curves=survival_curves,
            pillars=pillars,
            params=params_2g,
        )
        c_curves = np.array([
            calibrated[name] for name in names_sorted if name in calibrated
        ])
        n_calib = len(c_curves)

        # Default probabilities at maturity T
        # Interpolate from bootstrapped survival curves
        from src.cds_bootstrap import bootstrap_survival_curve, interpolate_survival
        spread_cols = [f"spread_{int(p)}Y_bps" for p in pillars]

        default_probs_T = np.zeros(n_calib)
        for i, name in enumerate([n for n in names_sorted if n in calibrated]):
            row = cds_spreads[cds_spreads["name"] == name].iloc[0]
            spreads = np.array([row[col] for col in spread_cols])
            h_rates, q_vals = bootstrap_survival_curve(
                spreads_bps=spreads,
                pillars=pillars,
                flat_rate=flat_rate,
                recovery=recovery,
            )
            q_T = interpolate_survival(T, pillars, q_vals, h_rates)
            default_probs_T[i] = 1.0 - q_T

        # Price tranches via MC
        model_etls = compute_expected_tranche_losses_mc(
            c_curves=c_curves,
            params=params_2g,
            recoveries=recoveries[:n_calib],
            notionals=np.ones(n_calib) / n_calib,
            pillars=pillars,
            maturity=T,
            attachments=CDX_ATTACHMENTS,
            detachments=CDX_DETACHMENTS,
            n_paths=N_PATHS,
            seed=seed,
        )

        # Convert to implied base correlations
        model_base_corrs = compute_base_correlation_smile(
            tranche_etls=model_etls.tolist(),
            default_probs_T=default_probs_T,
            lgds=lgds[:n_calib],
            notionals=np.ones(n_calib) / n_calib,
            attachments=CDX_ATTACHMENTS,
            detachments=CDX_DETACHMENTS,
            n_factor_points=80,
        )

        t_elapsed = time.time() - t0
        print(f"  T={T}Y: ETLs = {model_etls.round(4)}")
        print(f"  T={T}Y: Base corrs = {model_base_corrs.round(4)}")
        print(f"  Elapsed: {t_elapsed:.1f}s")

        results[T] = {
            "maturity": T,
            "model_etls": model_etls.tolist(),
            "model_base_corrs": model_base_corrs.tolist(),
            "default_probs_T": default_probs_T.tolist(),
            "n_calib": n_calib,
        }

    # -----------------------------------------------------------------------
    # Step 7-9: Plot and analyze
    # -----------------------------------------------------------------------
    _plot_term_structure(results, CDX_DETACHMENTS)
    _analyze_maturity_effect(results)
    _save_results_exp3(results)

    print("\n[Done] Experiment 3 complete. Results saved to results/")
    return results


def _plot_term_structure(results: dict, detachments: list) -> None:
    """Plot base-correlation curves for all maturities."""
    fig, ax = plt.subplots(figsize=(10, 6))

    det_pct = [d * 100 for d in detachments]
    colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(results)))

    for (T, res), color in zip(sorted(results.items()), colors):
        bc = np.array(res["model_base_corrs"])
        valid = ~np.isnan(bc)
        ax.plot(
            np.array(det_pct)[valid],
            bc[valid] * 100,
            "o-",
            color=color,
            linewidth=2,
            markersize=6,
            label=f"T = {T}Y",
        )

    ax.set_xlabel("Detachment Point (%)")
    ax.set_ylabel("Implied Base Correlation (%)")
    ax.set_title("Cross-Maturity Base-Correlation Term Structure\n"
                 "(Fixed 5Y Intensity Gamma Parameters)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(det_pct)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp3_term_structure.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp3_term_structure.png")


def _analyze_maturity_effect(results: dict) -> None:
    """Analyze and print the maturity effect on base correlations."""
    print("\n[Analysis] Maturity effect on implied base correlations:")
    print(f"{'Maturity':>10} | " + " | ".join(f"{d*100:.0f}%" for d in CDX_DETACHMENTS))
    print("-" * 70)

    for T in sorted(results.keys()):
        bc = np.array(results[T]["model_base_corrs"])
        bc_str = " | ".join(f"{b*100:6.1f}%" if not np.isnan(b) else "   NaN" for b in bc)
        print(f"{T:>10.0f}Y | {bc_str}")

    # Check if base correlations decline with maturity
    maturities = sorted(results.keys())
    if len(maturities) >= 2:
        bc_5y = np.array(results[5.0]["model_base_corrs"]) if 5.0 in results else None
        bc_7y = np.array(results[7.0]["model_base_corrs"]) if 7.0 in results else None

        if bc_5y is not None and bc_7y is not None:
            valid = ~np.isnan(bc_5y) & ~np.isnan(bc_7y)
            if np.any(valid):
                decline = np.mean(bc_5y[valid] - bc_7y[valid])
                print(f"\n  Average BC decline from 5Y to 7Y: {decline*100:.2f}%")
                if decline > 0:
                    print("  ✓ Confirmed: base correlations decline with maturity")
                else:
                    print("  ✗ Note: base correlations do not decline with maturity")


def _save_results_exp3(results: dict) -> None:
    """Save experiment 3 results."""
    rows = []
    for T, res in sorted(results.items()):
        for k, det in enumerate(CDX_DETACHMENTS):
            rows.append({
                "maturity": T,
                "detachment": det,
                "model_etl": res["model_etls"][k],
                "model_bc": res["model_base_corrs"][k],
            })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "exp3_term_structure.csv"), index=False)
    print("  Saved: results/exp3_term_structure.csv")

    # JSON summary
    summary = {
        str(T): {
            "model_base_corrs": res["model_base_corrs"],
            "model_etls": res["model_etls"],
        }
        for T, res in results.items()
    }
    with open(os.path.join(RESULTS_DIR, "exp3_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("  Saved: results/exp3_summary.json")


if __name__ == "__main__":
    results = run_exp3(n_names=50, seed=42, verbose=True)
