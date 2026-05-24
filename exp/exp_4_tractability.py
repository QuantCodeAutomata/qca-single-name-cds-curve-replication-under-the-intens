"""
exp_4_tractability.py
=====================
Experiment 4: Computational tractability and variance-reduction study for
Intensity Gamma tranche pricing.

Evaluates:
  1. Plain pseudo-random Monte Carlo pricing.
  2. Quasi-random Monte Carlo (Sobol sequences).
  3. Monte Carlo with approximate control variate.
  4. Convergence study: prices vs path count.
  5. Analytical single-name survival validation.
  6. Runtime and variance-reduction comparison.

Hardware/software details are logged for reproducibility.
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
import platform

from src.data_loader import load_all_data, CDS_PILLARS, FLAT_RATE
from src.cds_bootstrap import bootstrap_all_names
from src.intensity_gamma import (
    MultiGammaParams,
    interval_survival,
    model_survival_at_pillars,
)
from src.calibrate_single_name import calibrate_all_names
from src.gamma_subordinator import (
    simulate_business_time_path,
    simulate_default_times,
)
from src.portfolio_loss_mc import (
    price_all_tranches_mc,
    compute_expected_tranche_losses_mc,
    _align_c_curves,
)
from src.control_variate import price_tranche_with_control_variate
from src.market_conventions import CDX_ATTACHMENTS, CDX_DETACHMENTS


RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
os.makedirs(RESULTS_DIR, exist_ok=True)

# Representative tranche for benchmarking: equity [0-3%]
BENCH_ATTACHMENT = 0.00
BENCH_DETACHMENT = 0.03
BENCH_MATURITY = 5.0

PATH_COUNTS = [500, 1000, 2000, 5000]


def run_exp4(
    n_names: int = 50,
    seed: int = 42,
    verbose: bool = True,
) -> dict:
    """
    Run Experiment 4: Computational tractability study.

    Parameters
    ----------
    n_names : int
    seed : int
    verbose : bool

    Returns
    -------
    dict
        Benchmark results.
    """
    print("=" * 70)
    print("EXP 4: Computational Tractability and Variance Reduction")
    print("=" * 70)

    # Log hardware/software details
    hw_info = {
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "n_names": n_names,
    }
    print(f"\n[Hardware] {hw_info['platform']}, Python {hw_info['python_version']}")

    # -----------------------------------------------------------------------
    # Setup: Load data and calibrate
    # -----------------------------------------------------------------------
    print(f"\n[Setup] Loading data and calibrating ({n_names} names)...")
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

    params = MultiGammaParams(a=1.0, gammas=[0.3, 0.2], lambdas=[0.8, 2.0])
    calibrated = calibrate_all_names(
        survival_curves=survival_curves,
        pillars=pillars,
        params=params,
    )

    names_sorted = sorted(calibrated.keys())
    n_valid = len(names_sorted)
    c_curves = np.array([calibrated[name] for name in names_sorted])
    recoveries = np.full(n_valid, recovery)
    notionals = np.ones(n_valid) / n_valid
    lgds = 1.0 - recoveries

    # Survival probabilities at 5Y for control variate
    survival_probs_5y = np.array([
        survival_curves[name][-2]  # 5Y pillar (index 2 in [1,3,5,10])
        if len(pillars) > 2 else survival_curves[name][-1]
        for name in names_sorted
    ])

    print(f"  Calibrated {n_valid} names")

    # -----------------------------------------------------------------------
    # Step 5: Validate simulation against analytical survival
    # -----------------------------------------------------------------------
    print("\n[Step 5] Validating simulation against analytical survival...")
    validation_results = _validate_simulation(
        params, calibrated, survival_curves, pillars, seed
    )

    # -----------------------------------------------------------------------
    # Step 4: Benchmark three pricing modes
    # -----------------------------------------------------------------------
    print("\n[Step 4] Benchmarking pricing modes...")
    benchmark_results = {}

    # Mode 1: Plain pseudo-random MC
    print("\n  Mode 1: Plain pseudo-random Monte Carlo")
    mode1_results = _benchmark_mode(
        "plain_mc",
        c_curves, params, recoveries, notionals, pillars,
        BENCH_ATTACHMENT, BENCH_DETACHMENT, BENCH_MATURITY,
        survival_probs_5y, PATH_COUNTS, seed, use_quasi=False, use_cv=False
    )
    benchmark_results["plain_mc"] = mode1_results

    # Mode 2: Quasi-random MC (Sobol)
    print("\n  Mode 2: Quasi-random Monte Carlo (Sobol)")
    mode2_results = _benchmark_mode(
        "quasi_mc",
        c_curves, params, recoveries, notionals, pillars,
        BENCH_ATTACHMENT, BENCH_DETACHMENT, BENCH_MATURITY,
        survival_probs_5y, PATH_COUNTS, seed, use_quasi=True, use_cv=False
    )
    benchmark_results["quasi_mc"] = mode2_results

    # Mode 3: MC with control variate
    print("\n  Mode 3: Monte Carlo with control variate")
    mode3_results = _benchmark_cv(
        c_curves, params, recoveries, notionals, pillars,
        BENCH_ATTACHMENT, BENCH_DETACHMENT, BENCH_MATURITY,
        survival_probs_5y, PATH_COUNTS, seed
    )
    benchmark_results["cv_mc"] = mode3_results

    # -----------------------------------------------------------------------
    # Step 6-7: Convergence study
    # -----------------------------------------------------------------------
    print("\n[Step 6-7] Convergence study...")
    convergence_results = _convergence_study(
        c_curves, params, recoveries, notionals, pillars,
        BENCH_ATTACHMENT, BENCH_DETACHMENT, BENCH_MATURITY,
        seed
    )

    # -----------------------------------------------------------------------
    # Step 9: Report
    # -----------------------------------------------------------------------
    _print_benchmark_table(benchmark_results)
    _plot_convergence(convergence_results)
    _plot_variance_reduction(benchmark_results)
    _save_results_exp4(benchmark_results, convergence_results, validation_results, hw_info)

    print("\n[Done] Experiment 4 complete. Results saved to results/")

    return {
        "benchmark": benchmark_results,
        "convergence": convergence_results,
        "validation": validation_results,
        "hw_info": hw_info,
    }


def _validate_simulation(
    params: MultiGammaParams,
    calibrated: dict,
    survival_curves: dict,
    pillars: list,
    seed: int,
    n_paths: int = 10000,
    n_sample: int = 5,
) -> dict:
    """
    Validate MC simulation against analytical single-name survival.

    For a single name with constant intensity c, the survival probability
    at T should match the analytical formula.
    """
    rng = np.random.default_rng(seed)
    names = list(calibrated.keys())[:n_sample]
    results = {}

    for name in names:
        c_curve = calibrated[name]
        q_analytical = model_survival_at_pillars(c_curve, pillars, params)

        # MC estimate: simulate I_t and compute survival
        pillar_arr = np.array(pillars)
        I_paths = simulate_business_time_path(
            params, pillar_arr, n_paths, method="direct", rng=rng
        )

        # For each pillar, estimate survival probability
        q_mc = np.zeros(len(pillars))
        for k, T_k in enumerate(pillars):
            # Cumulative intensity up to T_k
            # Lambda_i(T_k) = sum_{j<=k} c_j * dI_j
            I_prev = np.zeros(n_paths)
            Lambda = np.zeros(n_paths)
            T_prev = 0.0
            for j in range(k + 1):
                I_j = I_paths[:, j]
                dI_j = I_j - I_prev
                Lambda += c_curve[j] * dI_j
                I_prev = I_j
                T_prev = pillars[j]

            # Survival: P(Lambda < V) where V ~ Exp(1)
            # = E[exp(-Lambda)]
            q_mc[k] = float(np.mean(np.exp(-Lambda)))

        max_err = float(np.max(np.abs(q_mc - q_analytical)))
        results[name] = {
            "q_analytical": q_analytical.tolist(),
            "q_mc": q_mc.tolist(),
            "max_error": max_err,
        }
        print(f"    {name}: max MC vs analytical error = {max_err:.4f}")

    mean_err = np.mean([r["max_error"] for r in results.values()])
    print(f"  Mean validation error: {mean_err:.4f}")
    return results


def _benchmark_mode(
    mode_name: str,
    c_curves: np.ndarray,
    params: MultiGammaParams,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    pillars: list,
    attachment: float,
    detachment: float,
    maturity: float,
    survival_probs_T: np.ndarray,
    path_counts: list,
    seed: int,
    use_quasi: bool,
    use_cv: bool,
) -> list:
    """Benchmark a pricing mode across different path counts."""
    results = []

    for n_paths in path_counts:
        t0 = time.time()

        # Use price_all_tranches_mc for protection leg PV (fair comparison across modes)
        tranche_results = price_all_tranches_mc(
            c_curves=c_curves,
            params=params,
            recoveries=recoveries,
            notionals=notionals,
            pillars=pillars,
            maturity=maturity,
            attachments=[attachment],
            detachments=[detachment],
            n_paths=n_paths,
            seed=seed,
            use_quasi_random=use_quasi,
        )
        first_key = list(tranche_results.keys())[0]
        etl = float(tranche_results[first_key]["protection_leg_pv"])

        elapsed = time.time() - t0

        # Estimate standard error via repeated runs
        etl_reps = []
        for rep in range(5):
            tr = price_all_tranches_mc(
                c_curves=c_curves,
                params=params,
                recoveries=recoveries,
                notionals=notionals,
                pillars=pillars,
                maturity=maturity,
                attachments=[attachment],
                detachments=[detachment],
                n_paths=n_paths,
                seed=seed + rep + 1,
                use_quasi_random=use_quasi,
            )
            fk = list(tr.keys())[0]
            etl_reps.append(float(tr[fk]["protection_leg_pv"]))

        se = float(np.std(etl_reps))

        results.append({
            "n_paths": n_paths,
            "etl": etl,
            "se": se,
            "runtime_s": elapsed,
        })
        print(f"    n_paths={n_paths:5d}: ETL={etl:.4f}, SE={se:.4f}, t={elapsed:.2f}s")

    return results


def _benchmark_cv(
    c_curves: np.ndarray,
    params: MultiGammaParams,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    pillars: list,
    attachment: float,
    detachment: float,
    maturity: float,
    survival_probs_T: np.ndarray,
    path_counts: list,
    seed: int,
) -> list:
    """Benchmark control variate pricing."""
    results = []

    for n_paths in path_counts:
        t0 = time.time()

        cv_result = price_tranche_with_control_variate(
            c_curves=c_curves,
            params=params,
            recoveries=recoveries,
            notionals=notionals,
            pillars=pillars,
            maturity=maturity,
            attachment=attachment,
            detachment=detachment,
            survival_probs_T=survival_probs_T,
            n_paths=n_paths,
            seed=seed,
        )

        elapsed = time.time() - t0

        results.append({
            "n_paths": n_paths,
            "etl": cv_result["protection_leg_pv"],
            "se_plain": cv_result["se_plain"],
            "se_cv": cv_result["se_cv"],
            "variance_reduction_ratio": cv_result["variance_reduction_ratio"],
            "runtime_s": elapsed,
        })
        print(f"    n_paths={n_paths:5d}: "
              f"SE_plain={cv_result['se_plain']:.4f}, "
              f"SE_cv={cv_result['se_cv']:.4f}, "
              f"VR={cv_result['variance_reduction_ratio']:.2f}x, "
              f"t={elapsed:.2f}s")

    return results


def _convergence_study(
    c_curves: np.ndarray,
    params: MultiGammaParams,
    recoveries: np.ndarray,
    notionals: np.ndarray,
    pillars: list,
    attachment: float,
    detachment: float,
    maturity: float,
    seed: int,
) -> dict:
    """Study convergence of ETL estimate with increasing path count."""
    path_counts_fine = [100, 250, 500, 1000, 2000, 5000, 10000]
    etls = []
    ses = []

    for n_paths in path_counts_fine:
        etl_reps = []
        for rep in range(3):
            etl = compute_expected_tranche_losses_mc(
                c_curves=c_curves,
                params=params,
                recoveries=recoveries,
                notionals=notionals,
                pillars=pillars,
                maturity=maturity,
                attachments=[attachment],
                detachments=[detachment],
                n_paths=n_paths,
                seed=seed + rep,
            )
            etl_reps.append(float(etl[0]))

        etls.append(np.mean(etl_reps))
        ses.append(np.std(etl_reps))

    return {
        "path_counts": path_counts_fine,
        "etls": etls,
        "ses": ses,
    }


def _print_benchmark_table(benchmark_results: dict) -> None:
    """Print benchmark comparison table."""
    print("\n[Benchmark Table]")
    print(f"{'Mode':<15} {'N_paths':<10} {'ETL':<10} {'SE':<10} {'Runtime(s)':<12}")
    print("-" * 60)

    for mode, results in benchmark_results.items():
        for r in results:
            se = r.get("se_cv", r.get("se", np.nan))
            print(f"{mode:<15} {r['n_paths']:<10} {r['etl']:<10.4f} "
                  f"{se:<10.4f} {r['runtime_s']:<12.3f}")


def _plot_convergence(convergence_results: dict) -> None:
    """Plot convergence of ETL estimate."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    path_counts = convergence_results["path_counts"]
    etls = convergence_results["etls"]
    ses = convergence_results["ses"]

    # ETL convergence
    ax = axes[0]
    ax.semilogx(path_counts, etls, "bo-", linewidth=2)
    ax.fill_between(
        path_counts,
        np.array(etls) - np.array(ses),
        np.array(etls) + np.array(ses),
        alpha=0.3,
    )
    ax.axhline(etls[-1], color="r", linestyle="--", label="Reference (10k paths)")
    ax.set_xlabel("Number of Paths")
    ax.set_ylabel("Expected Tranche Loss (ETL)")
    ax.set_title("ETL Convergence vs Path Count")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Standard error convergence
    ax = axes[1]
    ax.loglog(path_counts, ses, "ro-", linewidth=2, label="Empirical SE")
    # Theoretical 1/sqrt(N) line
    n_ref = path_counts[-1]
    se_ref = ses[-1]
    theoretical = [se_ref * np.sqrt(n_ref / n) for n in path_counts]
    ax.loglog(path_counts, theoretical, "k--", label="1/√N reference")
    ax.set_xlabel("Number of Paths")
    ax.set_ylabel("Standard Error")
    ax.set_title("SE Convergence (log-log)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_convergence.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp4_convergence.png")


def _plot_variance_reduction(benchmark_results: dict) -> None:
    """Plot variance reduction comparison."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    path_counts = [r["n_paths"] for r in benchmark_results["plain_mc"]]

    # SE comparison
    ax = axes[0]
    se_plain = [r["se"] for r in benchmark_results["plain_mc"]]
    se_cv = [r.get("se_cv", r.get("se", np.nan)) for r in benchmark_results["cv_mc"]]

    ax.loglog(path_counts, se_plain, "bo-", linewidth=2, label="Plain MC")
    ax.loglog(path_counts, se_cv, "rs-", linewidth=2, label="MC + Control Variate")
    ax.set_xlabel("Number of Paths")
    ax.set_ylabel("Standard Error")
    ax.set_title("Standard Error: Plain MC vs Control Variate")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Variance reduction ratio
    ax = axes[1]
    vr_ratios = [r.get("variance_reduction_ratio", 1.0) for r in benchmark_results["cv_mc"]]
    ax.bar(range(len(path_counts)), vr_ratios, tick_label=[str(n) for n in path_counts])
    ax.axhline(1.0, color="k", linestyle="--")
    ax.set_xlabel("Number of Paths")
    ax.set_ylabel("Variance Reduction Ratio")
    ax.set_title("Control Variate Variance Reduction")
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "exp4_variance_reduction.png"), dpi=150)
    plt.close()
    print("  Saved: results/exp4_variance_reduction.png")


def _save_results_exp4(
    benchmark_results: dict,
    convergence_results: dict,
    validation_results: dict,
    hw_info: dict,
) -> None:
    """Save experiment 4 results."""
    # Benchmark table
    rows = []
    for mode, results in benchmark_results.items():
        for r in results:
            row = {"mode": mode, **r}
            rows.append(row)

    pd.DataFrame(rows).to_csv(
        os.path.join(RESULTS_DIR, "exp4_benchmark.csv"), index=False
    )
    print("  Saved: results/exp4_benchmark.csv")

    # Convergence table
    conv_df = pd.DataFrame({
        "n_paths": convergence_results["path_counts"],
        "etl": convergence_results["etls"],
        "se": convergence_results["ses"],
    })
    conv_df.to_csv(os.path.join(RESULTS_DIR, "exp4_convergence.csv"), index=False)
    print("  Saved: results/exp4_convergence.csv")

    # Validation results
    val_rows = []
    for name, res in validation_results.items():
        val_rows.append({
            "name": name,
            "max_error": res["max_error"],
        })
    pd.DataFrame(val_rows).to_csv(
        os.path.join(RESULTS_DIR, "exp4_validation.csv"), index=False
    )
    print("  Saved: results/exp4_validation.csv")

    # Summary JSON
    summary = {
        "hw_info": hw_info,
        "benchmark_summary": {
            mode: {
                "mean_se": np.mean([r.get("se_cv", r.get("se", np.nan)) for r in results]),
                "mean_runtime_s": np.mean([r["runtime_s"] for r in results]),
            }
            for mode, results in benchmark_results.items()
        },
        "validation_mean_error": float(
            np.mean([r["max_error"] for r in validation_results.values()])
        ),
    }
    with open(os.path.join(RESULTS_DIR, "exp4_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print("  Saved: results/exp4_summary.json")


if __name__ == "__main__":
    results = run_exp4(n_names=50, seed=42, verbose=True)
