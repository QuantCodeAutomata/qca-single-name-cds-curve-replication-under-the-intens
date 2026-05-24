"""
test_calibrate_single_name.py
=============================
Tests for the calibrate_single_name module.

Validates:
  - Scalar root solve correctness
  - Exact fit at CDS pillars
  - Positivity of calibrated intensities
  - Robustness to edge cases
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.intensity_gamma import (
    MultiGammaParams,
    interval_survival,
    model_survival_at_pillars,
)
from src.calibrate_single_name import (
    solve_interval_intensity,
    calibrate_name,
    calibrate_all_names,
    compute_calibration_errors,
)


PARAMS_1G = MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[1.0])
PARAMS_2G = MultiGammaParams(a=1.0, gammas=[0.3, 0.2], lambdas=[0.8, 2.0])
PILLARS = [1.0, 3.0, 5.0, 10.0]


class TestSolveIntervalIntensity:
    """Tests for the scalar root solver."""

    def test_exact_recovery(self):
        """Test that solver recovers the exact intensity."""
        c_true = 0.5
        delta = 2.0
        p_mkt = interval_survival(c_true, delta, PARAMS_1G)
        c_solved = solve_interval_intensity(p_mkt, delta, PARAMS_1G)
        assert abs(c_solved - c_true) < 1e-8, \
            f"Expected c={c_true}, got c={c_solved}"

    def test_exact_recovery_two_gamma(self):
        """Test recovery for two-gamma specification."""
        c_true = 1.5
        delta = 1.0
        p_mkt = interval_survival(c_true, delta, PARAMS_2G)
        c_solved = solve_interval_intensity(p_mkt, delta, PARAMS_2G)
        assert abs(c_solved - c_true) < 1e-8

    def test_p_mkt_one_gives_zero(self):
        """Test that p_mkt = 1 gives c = 0."""
        c = solve_interval_intensity(1.0, 1.0, PARAMS_1G)
        assert c < 1e-10

    def test_invalid_p_mkt_zero(self):
        """Test that p_mkt = 0 raises ValueError."""
        with pytest.raises(ValueError):
            solve_interval_intensity(0.0, 1.0, PARAMS_1G)

    def test_invalid_p_mkt_negative(self):
        """Test that p_mkt < 0 raises ValueError."""
        with pytest.raises(ValueError):
            solve_interval_intensity(-0.1, 1.0, PARAMS_1G)

    def test_invalid_p_mkt_greater_than_one(self):
        """Test that p_mkt > 1 raises ValueError."""
        with pytest.raises(ValueError):
            solve_interval_intensity(1.1, 1.0, PARAMS_1G)

    def test_invalid_delta_zero(self):
        """Test that delta = 0 raises ValueError."""
        with pytest.raises(ValueError):
            solve_interval_intensity(0.5, 0.0, PARAMS_1G)

    def test_non_negative_result(self):
        """Test that result is always non-negative."""
        for p_mkt in [0.99, 0.9, 0.5, 0.1, 0.01]:
            c = solve_interval_intensity(p_mkt, 1.0, PARAMS_1G)
            assert c >= 0, f"Negative intensity {c} for p_mkt={p_mkt}"

    def test_monotone_in_p_mkt(self):
        """Test that c is monotone decreasing in p_mkt (higher survival = lower intensity)."""
        p_values = [0.99, 0.9, 0.7, 0.5, 0.3, 0.1]
        c_values = [solve_interval_intensity(p, 1.0, PARAMS_1G) for p in p_values]
        assert all(c_values[i] <= c_values[i+1] for i in range(len(c_values)-1)), \
            "c not monotone decreasing in p_mkt"

    def test_various_deltas(self):
        """Test solver for various interval lengths."""
        c_true = 0.3
        for delta in [0.5, 1.0, 2.0, 5.0]:
            p_mkt = interval_survival(c_true, delta, PARAMS_1G)
            c_solved = solve_interval_intensity(p_mkt, delta, PARAMS_1G)
            assert abs(c_solved - c_true) < 1e-7, \
                f"Failed for delta={delta}: expected {c_true}, got {c_solved}"

    def test_high_intensity(self):
        """Test solver for high intensity values."""
        c_true = 10.0
        delta = 1.0
        p_mkt = interval_survival(c_true, delta, PARAMS_1G)
        c_solved = solve_interval_intensity(p_mkt, delta, PARAMS_1G)
        assert abs(c_solved - c_true) < 1e-5


class TestCalibrateName:
    """Tests for single-name calibration."""

    def _make_survival_probs(self, c_curve, params=PARAMS_1G):
        """Helper to generate survival probs from intensities."""
        return model_survival_at_pillars(c_curve, PILLARS, params)

    def test_exact_fit_one_gamma(self):
        """Test exact fit for 1-gamma specification."""
        c_true = np.array([0.5, 0.3, 0.2, 0.1])
        q_mkt = self._make_survival_probs(c_true, PARAMS_1G)
        c_calib = calibrate_name(q_mkt, PILLARS, PARAMS_1G)
        assert np.allclose(c_calib, c_true, atol=1e-8), \
            f"Calibration failed: expected {c_true}, got {c_calib}"

    def test_exact_fit_two_gamma(self):
        """Test exact fit for 2-gamma specification."""
        c_true = np.array([1.0, 0.8, 0.5, 0.3])
        q_mkt = self._make_survival_probs(c_true, PARAMS_2G)
        c_calib = calibrate_name(q_mkt, PILLARS, PARAMS_2G)
        assert np.allclose(c_calib, c_true, atol=1e-8)

    def test_model_survival_matches_market(self):
        """Test that model survival matches market after calibration."""
        c_true = np.array([0.5, 0.3, 0.2, 0.1])
        q_mkt = self._make_survival_probs(c_true, PARAMS_1G)
        c_calib = calibrate_name(q_mkt, PILLARS, PARAMS_1G)
        q_model = model_survival_at_pillars(c_calib, PILLARS, PARAMS_1G)
        assert np.allclose(q_model, q_mkt, atol=1e-8)

    def test_positivity(self):
        """Test that all calibrated intensities are non-negative."""
        c_true = np.array([0.5, 0.3, 0.2, 0.1])
        q_mkt = self._make_survival_probs(c_true, PARAMS_1G)
        c_calib = calibrate_name(q_mkt, PILLARS, PARAMS_1G)
        assert np.all(c_calib >= 0)

    def test_invalid_survival_probs(self):
        """Test that invalid survival probs raise assertion."""
        with pytest.raises(AssertionError):
            calibrate_name(np.array([1.1, 0.8, 0.6, 0.4]), PILLARS, PARAMS_1G)

    def test_invalid_negative_survival(self):
        """Test that negative survival probs raise assertion."""
        with pytest.raises(AssertionError):
            calibrate_name(np.array([-0.1, 0.8, 0.6, 0.4]), PILLARS, PARAMS_1G)

    def test_single_pillar(self):
        """Test calibration with single pillar."""
        c_true = np.array([0.5])
        q_mkt = model_survival_at_pillars(c_true, [5.0], PARAMS_1G)
        c_calib = calibrate_name(q_mkt, [5.0], PARAMS_1G)
        assert abs(c_calib[0] - c_true[0]) < 1e-8

    def test_high_spread_name(self):
        """Test calibration for high-spread (high-intensity) name."""
        c_true = np.array([5.0, 4.0, 3.0, 2.0])
        q_mkt = self._make_survival_probs(c_true, PARAMS_1G)
        c_calib = calibrate_name(q_mkt, PILLARS, PARAMS_1G)
        assert np.allclose(c_calib, c_true, atol=1e-5)

    def test_low_spread_name(self):
        """Test calibration for low-spread (low-intensity) name."""
        c_true = np.array([0.01, 0.01, 0.01, 0.01])
        q_mkt = self._make_survival_probs(c_true, PARAMS_1G)
        c_calib = calibrate_name(q_mkt, PILLARS, PARAMS_1G)
        assert np.allclose(c_calib, c_true, atol=1e-6)


class TestCalibrateAllNames:
    """Tests for portfolio-level calibration."""

    def _make_portfolio(self, n_names=10, params=PARAMS_1G):
        """Helper to create a synthetic portfolio."""
        rng = np.random.default_rng(42)
        c_curves = rng.uniform(0.1, 2.0, size=(n_names, len(PILLARS)))
        # Ensure decreasing intensities (typical)
        c_curves = np.sort(c_curves, axis=1)[:, ::-1]
        survival_curves = {}
        for i in range(n_names):
            q = model_survival_at_pillars(c_curves[i], PILLARS, params)
            survival_curves[f"NAME_{i:03d}"] = q
        return survival_curves, c_curves

    def test_all_names_calibrated(self):
        """Test that all valid names are calibrated."""
        survival_curves, _ = self._make_portfolio(n_names=10)
        calibrated = calibrate_all_names(survival_curves, PILLARS, PARAMS_1G)
        assert len(calibrated) == 10

    def test_exact_fit_all_names(self):
        """Test exact fit for all names."""
        survival_curves, c_true = self._make_portfolio(n_names=5)
        calibrated = calibrate_all_names(survival_curves, PILLARS, PARAMS_1G)

        for i, name in enumerate(sorted(calibrated.keys())):
            c_calib = calibrated[name]
            q_model = model_survival_at_pillars(c_calib, PILLARS, PARAMS_1G)
            q_mkt = survival_curves[name]
            assert np.allclose(q_model, q_mkt, atol=1e-8), \
                f"Fit failed for {name}"


class TestComputeCalibrationErrors:
    """Tests for calibration error computation."""

    def test_zero_errors_for_exact_fit(self):
        """Test that errors are zero for exact fit."""
        c_true = np.array([0.5, 0.3, 0.2, 0.1])
        q_mkt = model_survival_at_pillars(c_true, PILLARS, PARAMS_1G)
        survival_curves = {"NAME_000": q_mkt}
        calibrated = calibrate_all_names(survival_curves, PILLARS, PARAMS_1G)

        errors_df = compute_calibration_errors(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert errors_df["abs_error"].max() < 1e-8

    def test_output_columns(self):
        """Test that output has required columns."""
        c_true = np.array([0.5, 0.3, 0.2, 0.1])
        q_mkt = model_survival_at_pillars(c_true, PILLARS, PARAMS_1G)
        survival_curves = {"NAME_000": q_mkt}
        calibrated = calibrate_all_names(survival_curves, PILLARS, PARAMS_1G)

        errors_df = compute_calibration_errors(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        required_cols = ["name", "pillar", "Q_mkt", "Q_model", "error", "abs_error"]
        for col in required_cols:
            assert col in errors_df.columns

    def test_output_length(self):
        """Test that output has correct number of rows."""
        n_names = 3
        survival_curves = {}
        for i in range(n_names):
            c = np.array([0.5, 0.3, 0.2, 0.1]) * (i + 1) * 0.5
            q = model_survival_at_pillars(c, PILLARS, PARAMS_1G)
            survival_curves[f"NAME_{i:03d}"] = q

        calibrated = calibrate_all_names(survival_curves, PILLARS, PARAMS_1G)
        errors_df = compute_calibration_errors(
            survival_curves, calibrated, PILLARS, PARAMS_1G
        )
        assert len(errors_df) == n_names * len(PILLARS)
