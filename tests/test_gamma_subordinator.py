"""
test_gamma_subordinator.py
==========================
Tests for the gamma_subordinator module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.intensity_gamma import MultiGammaParams
from src.gamma_subordinator import (
    simulate_gamma_increments_direct,
    simulate_business_time_path,
    simulate_default_times,
)


PARAMS_1G = MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[1.0])
PARAMS_2G = MultiGammaParams(a=1.0, gammas=[0.3, 0.2], lambdas=[0.8, 2.0])
PILLARS = np.array([1.0, 3.0, 5.0, 10.0])


class TestSimulateGammaIncrementsDirect:
    """Tests for direct gamma increment simulation."""

    def test_output_shape(self):
        """Test output shape."""
        time_grid = np.array([1.0, 3.0, 5.0])
        I = simulate_gamma_increments_direct(PARAMS_1G, time_grid, n_paths=100)
        assert I.shape == (100, 3)

    def test_non_negative(self):
        """Test that business time is non-negative."""
        time_grid = np.array([1.0, 3.0, 5.0])
        I = simulate_gamma_increments_direct(PARAMS_1G, time_grid, n_paths=1000)
        assert np.all(I >= 0)

    def test_monotone_increasing(self):
        """Test that business time is monotone increasing."""
        time_grid = np.array([1.0, 3.0, 5.0, 10.0])
        I = simulate_gamma_increments_direct(PARAMS_1G, time_grid, n_paths=100)
        assert np.all(np.diff(I, axis=1) >= 0)

    def test_mean_matches_theory(self):
        """Test that E[I_t] = (a + sum_j gamma_j/lambda_j) * t."""
        time_grid = np.array([1.0, 5.0, 10.0])
        n_paths = 50000
        rng = np.random.default_rng(42)
        I = simulate_gamma_increments_direct(PARAMS_1G, time_grid, n_paths, rng)

        # E[I_t] = a*t + sum_j gamma_j/lambda_j * t
        expected_mean = (PARAMS_1G.a + np.sum(PARAMS_1G.gammas / PARAMS_1G.lambdas))
        for k, t in enumerate(time_grid):
            empirical_mean = np.mean(I[:, k])
            theoretical_mean = expected_mean * t
            # Allow 2% relative error for large sample
            assert abs(empirical_mean - theoretical_mean) / theoretical_mean < 0.02, \
                f"Mean mismatch at t={t}: empirical={empirical_mean:.4f}, theoretical={theoretical_mean:.4f}"

    def test_variance_matches_theory(self):
        """Test that Var[I_t] = sum_j gamma_j/lambda_j^2 * t."""
        time_grid = np.array([5.0])
        n_paths = 50000
        rng = np.random.default_rng(42)
        I = simulate_gamma_increments_direct(PARAMS_1G, time_grid, n_paths, rng)

        # Var[I_t] = sum_j gamma_j/lambda_j^2 * t (gamma component only)
        t = 5.0
        theoretical_var = np.sum(PARAMS_1G.gammas / PARAMS_1G.lambdas**2) * t
        empirical_var = np.var(I[:, 0])
        # Allow 5% relative error
        assert abs(empirical_var - theoretical_var) / theoretical_var < 0.05

    def test_reproducibility(self):
        """Test reproducibility with same seed."""
        time_grid = np.array([1.0, 5.0])
        rng1 = np.random.default_rng(42)
        rng2 = np.random.default_rng(42)
        I1 = simulate_gamma_increments_direct(PARAMS_1G, time_grid, 100, rng1)
        I2 = simulate_gamma_increments_direct(PARAMS_1G, time_grid, 100, rng2)
        assert np.allclose(I1, I2)


class TestSimulateBusinessTimePath:
    """Tests for business time path simulation."""

    def test_direct_method(self):
        """Test direct simulation method."""
        time_grid = np.array([1.0, 3.0, 5.0])
        I = simulate_business_time_path(PARAMS_1G, time_grid, n_paths=100)
        assert I.shape == (100, 3)
        assert np.all(I >= 0)

    def test_invalid_method(self):
        """Test that invalid method raises ValueError."""
        time_grid = np.array([1.0, 5.0])
        with pytest.raises(ValueError):
            simulate_business_time_path(PARAMS_1G, time_grid, 10, method="invalid")

    def test_two_gamma(self):
        """Test with two-gamma specification."""
        time_grid = np.array([1.0, 5.0])
        I = simulate_business_time_path(PARAMS_2G, time_grid, n_paths=100)
        assert I.shape == (100, 2)
        assert np.all(I >= 0)


class TestSimulateDefaultTimes:
    """Tests for default time simulation."""

    def test_output_shape(self):
        """Test output shape."""
        n_paths, n_names = 100, 5
        time_grid = PILLARS
        c_curves = np.ones((n_names, len(PILLARS))) * 0.5
        rng = np.random.default_rng(42)
        I_paths = simulate_business_time_path(PARAMS_1G, time_grid, n_paths, rng=rng)
        tau = simulate_default_times(I_paths, time_grid, c_curves, PILLARS, rng=rng)
        assert tau.shape == (n_paths, n_names)

    def test_default_times_positive(self):
        """Test that default times are positive."""
        n_paths, n_names = 100, 5
        time_grid = PILLARS
        c_curves = np.ones((n_names, len(PILLARS))) * 0.5
        rng = np.random.default_rng(42)
        I_paths = simulate_business_time_path(PARAMS_1G, time_grid, n_paths, rng=rng)
        tau = simulate_default_times(I_paths, time_grid, c_curves, PILLARS, rng=rng)
        # Default times should be positive (or inf)
        assert np.all(tau > 0)

    def test_high_intensity_mostly_defaults(self):
        """Test that high intensity leads to mostly defaults by maturity."""
        n_paths, n_names = 1000, 5
        time_grid = PILLARS
        c_curves = np.ones((n_names, len(PILLARS))) * 10.0  # Very high intensity
        rng = np.random.default_rng(42)
        I_paths = simulate_business_time_path(PARAMS_1G, time_grid, n_paths, rng=rng)
        tau = simulate_default_times(I_paths, time_grid, c_curves, PILLARS, rng=rng)
        # Most names should default by maturity (10Y)
        default_rate = np.mean(tau <= 10.0)
        assert default_rate > 0.9, f"Expected high default rate, got {default_rate:.2f}"

    def test_zero_intensity_no_defaults(self):
        """Test that zero intensity gives no defaults."""
        n_paths, n_names = 100, 5
        time_grid = PILLARS
        c_curves = np.zeros((n_names, len(PILLARS)))  # Zero intensity
        rng = np.random.default_rng(42)
        I_paths = simulate_business_time_path(PARAMS_1G, time_grid, n_paths, rng=rng)
        tau = simulate_default_times(I_paths, time_grid, c_curves, PILLARS, rng=rng)
        # No defaults should occur
        assert np.all(np.isinf(tau))

    def test_survival_probability_matches_analytical(self):
        """Test that MC survival probability matches analytical formula."""
        from src.intensity_gamma import model_survival_at_pillars

        n_paths = 20000
        n_names = 1
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        c_curves = c_curve.reshape(1, -1)

        rng = np.random.default_rng(42)
        I_paths = simulate_business_time_path(PARAMS_1G, PILLARS, n_paths, rng=rng)
        tau = simulate_default_times(I_paths, PILLARS, c_curves, PILLARS, rng=rng)

        # MC survival at each pillar
        q_analytical = model_survival_at_pillars(c_curve, PILLARS.tolist(), PARAMS_1G)

        for k, T in enumerate(PILLARS):
            # tau shape: (n_paths, n_names=1), so tau[:, 0] gives default times for name 0
            q_mc = float(np.mean(tau[:, 0] > T))
            # Allow 5% absolute error for 20k paths
            assert abs(q_mc - q_analytical[k]) < 0.05, \
                f"MC survival {q_mc:.4f} vs analytical {q_analytical[k]:.4f} at T={T}"
