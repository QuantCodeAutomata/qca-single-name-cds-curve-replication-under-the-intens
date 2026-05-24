"""
test_validation.py
==================
Tests for the validation module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.intensity_gamma import MultiGammaParams, model_survival_at_pillars
from src.calibrate_single_name import calibrate_all_names
from src.validation import (
    check_survival_mismatch,
    check_positivity,
    check_monotonicity,
    check_scaling_invariance,
    run_all_validation_checks,
)


PARAMS_1G = MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[1.0])
PILLARS = [1.0, 3.0, 5.0, 10.0]


def make_test_portfolio(n_names=5, params=PARAMS_1G):
    """Helper to create a test portfolio with known intensities."""
    rng = np.random.default_rng(42)
    c_curves_true = {}
    survival_curves = {}
    calibrated = {}

    for i in range(n_names):
        name = f"NAME_{i:03d}"
        c = rng.uniform(0.1, 1.0, size=len(PILLARS))
        c = np.sort(c)[::-1]  # Decreasing intensities
        c_curves_true[name] = c
        q = model_survival_at_pillars(c, PILLARS, params)
        survival_curves[name] = q

    calibrated = calibrate_all_names(survival_curves, PILLARS, params)
    return survival_curves, calibrated


class TestCheckSurvivalMismatch:
    """Tests for survival mismatch check."""

    def test_zero_mismatch_for_exact_fit(self):
        """Test that mismatch is zero for exact calibration."""
        survival_curves, calibrated = make_test_portfolio()
        errors = check_survival_mismatch(
            survival_curves, calibrated, PILLARS, PARAMS_1G, tol=1e-8
        )
        assert max(errors.values()) < 1e-8

    def test_returns_dict(self):
        """Test that result is a dictionary."""
        survival_curves, calibrated = make_test_portfolio()
        errors = check_survival_mismatch(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert isinstance(errors, dict)

    def test_all_names_present(self):
        """Test that all calibrated names are in the result."""
        survival_curves, calibrated = make_test_portfolio()
        errors = check_survival_mismatch(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert set(errors.keys()) == set(calibrated.keys())


class TestCheckPositivity:
    """Tests for positivity check."""

    def test_all_positive_for_valid_calibration(self):
        """Test that all intensities are positive for valid calibration."""
        survival_curves, calibrated = make_test_portfolio()
        results = check_positivity(calibrated)
        assert all(results.values())

    def test_returns_dict(self):
        """Test that result is a dictionary."""
        survival_curves, calibrated = make_test_portfolio()
        results = check_positivity(calibrated)
        assert isinstance(results, dict)

    def test_detects_negative(self):
        """Test that negative intensities are detected."""
        calibrated = {"NAME_000": np.array([-0.1, 0.3, 0.2, 0.1])}
        results = check_positivity(calibrated, tol=0.0)
        assert not results["NAME_000"]


class TestCheckMonotonicity:
    """Tests for monotonicity check."""

    def test_monotone_curves_pass(self):
        """Test that monotone survival curves pass."""
        survival_curves = {
            "NAME_000": np.array([0.9, 0.7, 0.5, 0.3]),
            "NAME_001": np.array([0.95, 0.85, 0.75, 0.60]),
        }
        results = check_monotonicity(survival_curves)
        assert all(results.values())

    def test_non_monotone_fails(self):
        """Test that non-monotone survival curves fail."""
        survival_curves = {
            "NAME_000": np.array([0.9, 0.95, 0.5, 0.3]),  # Non-monotone
        }
        results = check_monotonicity(survival_curves)
        assert not results["NAME_000"]

    def test_returns_dict(self):
        """Test that result is a dictionary."""
        survival_curves = {"NAME_000": np.array([0.9, 0.7, 0.5, 0.3])}
        results = check_monotonicity(survival_curves)
        assert isinstance(results, dict)


class TestCheckScalingInvariance:
    """Tests for scaling invariance check."""

    def test_invariance_holds(self):
        """Test that scaling invariance holds for valid calibration."""
        survival_curves, calibrated = make_test_portfolio(n_names=3)
        df = check_scaling_invariance(
            survival_curves, PILLARS, PARAMS_1G,
            scales=[2.0, 5.0], tol=1e-8, n_sample=3
        )
        assert df["pass"].all(), f"Scaling invariance failed:\n{df}"

    def test_returns_dataframe(self):
        """Test that result is a DataFrame."""
        import pandas as pd
        survival_curves, calibrated = make_test_portfolio(n_names=2)
        df = check_scaling_invariance(
            survival_curves, PILLARS, PARAMS_1G, n_sample=2
        )
        assert isinstance(df, pd.DataFrame)

    def test_output_columns(self):
        """Test that output has required columns."""
        survival_curves, calibrated = make_test_portfolio(n_names=2)
        df = check_scaling_invariance(
            survival_curves, PILLARS, PARAMS_1G, n_sample=2
        )
        assert "name" in df.columns
        assert "scale" in df.columns
        assert "max_survival_diff" in df.columns
        assert "pass" in df.columns


class TestRunAllValidationChecks:
    """Tests for the comprehensive validation runner."""

    def test_runs_without_error(self):
        """Test that validation runs without error."""
        survival_curves, calibrated = make_test_portfolio(n_names=5)
        summary = run_all_validation_checks(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert isinstance(summary, dict)

    def test_summary_keys(self):
        """Test that summary has required keys."""
        survival_curves, calibrated = make_test_portfolio(n_names=5)
        summary = run_all_validation_checks(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        required_keys = [
            "max_survival_mismatch",
            "mean_survival_mismatch",
            "positivity_pass_rate",
            "monotonicity_pass_rate",
            "scaling_pass_rate",
        ]
        for key in required_keys:
            assert key in summary, f"Missing key: {key}"

    def test_pass_rates_in_range(self):
        """Test that pass rates are in [0, 1]."""
        survival_curves, calibrated = make_test_portfolio(n_names=5)
        summary = run_all_validation_checks(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert 0.0 <= summary["positivity_pass_rate"] <= 1.0
        assert 0.0 <= summary["monotonicity_pass_rate"] <= 1.0
        assert 0.0 <= summary["scaling_pass_rate"] <= 1.0

    def test_exact_calibration_passes_all(self):
        """Test that exact calibration passes all checks."""
        survival_curves, calibrated = make_test_portfolio(n_names=5)
        summary = run_all_validation_checks(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert summary["max_survival_mismatch"] < 1e-8
        assert summary["positivity_pass_rate"] == 1.0
        assert summary["monotonicity_pass_rate"] == 1.0
        assert summary["scaling_pass_rate"] == 1.0
