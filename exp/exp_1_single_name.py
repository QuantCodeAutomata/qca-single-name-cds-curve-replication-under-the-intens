"""
exp_1_single_name.py
====================
Experiment 1: Single-name CDS curve replication under the Intensity Gamma model.

Replicates the paper's inner calibration claim: for any fixed multigamma
business-time parameter vector, each reference name can be calibrated exactly
or near-exactly to its market CDS-implied survival curve by solving a scalar
nonlinear equation interval by interval for piecewise-constant business-time
intensities c_i(t).

Assumptions logged:
  - Pricing date: 2024-01-15 (synthetic)
  - Recovery rate: 40% flat
  - Discount curve: flat 5% continuously compounded
  - Portfolio: 125-name synthetic CDX-like basket
  - CDS pillars: 1Y, 3Y, 5Y, 10Y
  - Business-time parameters: a=1 (normalized), tested with 1-gamma and 2-gamma specs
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

from src.data_loader import load_all_data, CDS_PILLARS
from src.cds_bootstrap import bootstrap_all_names
from src.intensity_gamma import MultiGammaParams, model_survival_at_pillars
from src.calibrate_single_name import (
    calibrate_all_names,
    compute_calibration_errors,
)
from src.validation import run_all_validation_checks


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)


def run_exp1(
    n_names: int = 125,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run Experiment 1: Single-name CDS curve replication.

    Parameters
    ----------
    n_names : int
        Number of names in the portfolio.
    seed : int
        Random seed for synthetic data generation.
    verbose : bool
        Print progress.

    Returns
    -------
    dict
        Experiment results including calibration errors and validation summary.
    """
    print("=" * 70)
    print("EXP 1: Single-Name CDS Curve Replication — Intensity Gamma Model")
    print("=" * 70)

    # -----------------------------------------------------------------------
    # Step 1: Load data
    # -----------------------------------------------------------------------
    print("\n[Step 1] Loading synthetic CDS data...")
    data = load_all_data(n_names=n_names, seed=seed)
    cds_spreads = data["cds_spreads"]
    pillars = data["pillars"]
    recovery = data["recovery_rate"]
    flat_rate = data["flat_rate"]

    print(f"  Portfolio: {n_names} names, pillars = {pillars}")
    print(f"  Recovery: {recovery:.0%}, Flat rate: {flat_rate:.1%}")
    print(f"  Spread range (5Y): "
          f"{cds_spreads['spread_5Y_bps'].min():.1f} – "
          f"{cds_spreads['spread_5Y_bps'].max():.1f} bps")

    # -----------------------------------------------------------------------
    # Step 2: Bootstrap survival curves
    # -----------------------------------------------------------------------
    print("\n[Step 2] Bootstrapping market survival curves...")
    t0 = time.time()
    survival_curves = bootstrap_all_names(
        cds_spreads_df=cds_spreads,
        pillars=pillars,
        flat_rate=flat_rate,
        recovery=recovery,
    )
    t_bootstrap = time.time() - t0
    print(f"  Bootstrapped {len(survival_curves)} names in {t_bootstrap:.2f}s")

    # -----------------------------------------------------------------------
    # Step 3: Define business-time parameter sets
    # -----------------------------------------------------------------------
    # One-gamma specification (n=1)
    params_1g = MultiGammaParams(
        a=1.0,
        gammas=[0.5],
        lambdas=[1.0],
    )

    # Two-gamma specification (n=2)
    params_2g = MultiGammaParams(
        a=1.0,
        gammas=[0.3, 0.2],
        lambdas=[0.8, 2.0],
    )

    results = {}

    for spec_name, params in [("1-gamma", params_1g), ("2-gamma", params_2g)]:
        print(f"\n[Step 3-8] Calibrating with {spec_name} specification: {params}")

        # -------------------------------------------------------------------
        # Step 4-6: Calibrate all names
        # -------------------------------------------------------------------
        t0 = time.time()
        calibrated = calibrate_all_names(
            survival_curves=survival_curves,
            pillars=pillars,
            params=params,
        )
        t_calib = time.time() - t0
        print(f"  Calibrated {len(calibrated)} names in {t_calib:.3f}s "
              f"({t_calib/len(calibrated)*1000:.2f} ms/name)")

        # -------------------------------------------------------------------
        # Step 8: Compute calibration errors
        # -------------------------------------------------------------------
        errors_df = compute_calibration_errors(
            survival_curves=survival_curves,
            calibrated_intensities=calibrated,
            pillars=pillars,
            params=params,
        )

        max_err = errors_df["abs_error"].max()
        mean_err = errors_df["abs_error"].mean()
        print(f"  Max survival mismatch:  {max_err:.2e}")
        print(f"  Mean survival mismatch: {mean_err:.2e}")

        # -------------------------------------------------------------------
        # Step 9: Validation checks
        # -------------------------------------------------------------------
        validation = run_all_validation_checks(
            survival_curves=survival_curves,
            calibrated_intensities=calibrated,
            pillars=pillars,
            params=params,
        )

        results[spec_name] = {
            "params": str(params),
            "n_calibrated": len(calibrated),
            "calibration_time_s": t_calib,
            "max_survival_mismatch": float(max_err),
            "mean_survival_mismatch": float(mean_err),
            "positivity_pass_rate": float(validation["positivity_pass_rate"]),
            "monotonicity_pass_rate": float(validation["monotonicity_pass_rate"]),
            "scaling_pass_rate": float(validation["scaling_pass_rate"]),
            "errors_df": errors_df,
            "calibrated": calibrated,
            "validation": validation,
        }

    # -----------------------------------------------------------------------
    # Step 10: Plots and reporting
    # -----------------------------------------------------------------------
    _plot_survival_curves(survival_curves, results, pillars)
    _plot_intensity_curves(results, pillars)
    _plot_calibration_errors(results)

    # Save summary
    summary = {
        spec: {k: v for k, v in r.items() if k not in ("errors_df", "calibrated", "validation")}
        for spec, r in results.items()
    }
    _save_results(summary, survival_curves, results)

    print("\n[Done] Experiment 1 complete. Results saved to results/")
    return results


def _plot_survival_curves(
    survival_curves: dict,
    results: dict,
    pillars: list,
    n_sample: int = 5,
) -> None:
    """Plot market vs model survival curves for a sample of names."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    names_sample = list(survival_curves.keys())[:n_sample]
    T_fine = np.linspace(0, 10, 100)

    for ax_idx, (spec_name, res) in enumerate(results.items()):
        ax = axes[ax_idx]
        calibrated = res["calibrated"]

        for name in names_sample:
            if name not in calibrated:
                continue
            q_mkt = survival_curves[name]
            c_curve = calibrated[name]

            # Market survival (pillar points)
            T_plot = [0.0] + pillars
            Q_mkt_plot = [1.0] + list(q_mkt)
            ax.plot(T_plot, Q_mkt_plot, "o--", alpha=0.7, label=f"{name} (mkt)")

            # Model survival (fine grid)
            from src.intensity_gamma import full_survival_probability
            from src.intensity_gamma import MultiGammaParams as MGP
            params_str = res["params"]
            # Re-extract params from results
            if "1-gamma" in spec_name:
                params = MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[1.0])
            else:
                params = MultiGammaParams(a=1.0, gammas=[0.3, 0.2], lambdas=[0.8, 2.0])

            Q_model = [full_survival_probability(T, c_curve, pillars, params) for T in T_fine]
            ax.plot(T_fine, Q_model, "-", alpha=0.5)

        ax.set_title(f"Survival Curves — {spec_name}")
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Survival Probability Q(T)")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_survival_curves.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp1_survival_curves.png")


def _plot_intensity_curves(results: dict, pillars: list) -> None:
    """Plot calibrated intensity curves for a sample of names."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, (spec_name, res) in enumerate(results.items()):
        ax = axes[ax_idx]
        calibrated = res["calibrated"]
        names_sample = list(calibrated.keys())[:10]

        for name in names_sample:
            c_curve = calibrated[name]
            ax.step(pillars, c_curve, where="post", alpha=0.6, label=name)

        ax.set_title(f"Calibrated Intensities c_i(t) — {spec_name}")
        ax.set_xlabel("Maturity (years)")
        ax.set_ylabel("Business-time Intensity c_i,k")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_intensity_curves.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp1_intensity_curves.png")


def _plot_calibration_errors(results: dict) -> None:
    """Plot calibration error distribution."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for ax_idx, (spec_name, res) in enumerate(results.items()):
        ax = axes[ax_idx]
        errors_df = res["errors_df"]

        for pillar in errors_df["pillar"].unique():
            subset = errors_df[errors_df["pillar"] == pillar]["abs_error"]
            ax.hist(
                np.log10(subset + 1e-16),
                bins=30,
                alpha=0.6,
                label=f"T={pillar}Y",
            )

        ax.set_title(f"Calibration Error Distribution — {spec_name}")
        ax.set_xlabel("log10(|Q_model - Q_mkt|)")
        ax.set_ylabel("Count")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp1_calibration_errors.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp1_calibration_errors.png")


def _save_results(summary: dict, survival_curves: dict, results: dict) -> None:
    """Save numerical results to CSV and JSON."""
    # Save errors DataFrame
    for spec_name, res in results.items():
        errors_df = res["errors_df"]
        fname = f"exp1_errors_{spec_name.replace('-', '_')}.csv"
        errors_df.to_csv(os.path.join(RESULTS_DIR, fname), index=False)
        print(f"  Saved: results/{fname}")

    # Save summary JSON
    with open(os.path.join(RESULTS_DIR, "exp1_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("  Saved: results/exp1_summary.json")

    # Save intensity statistics
    records = []
    for spec_name, res in results.items():
        for name, c_curve in res["calibrated"].items():
            records.append({
                "spec": spec_name,
                "name": name,
                "c_min": float(np.min(c_curve)),
                "c_max": float(np.max(c_curve)),
                "c_mean": float(np.mean(c_curve)),
            })
    pd.DataFrame(records).to_csv(
        os.path.join(RESULTS_DIR, "exp1_intensities.csv"), index=False
    )
    print("  Saved: results/exp1_intensities.csv")


if __name__ == "__main__":
    results = run_exp1(n_names=125, seed=42, verbose=True)
