"""
test_intensity_gamma.py
=======================
Tests for the intensity_gamma module.

Validates:
  - Interval survival formula correctness
  - Boundary conditions
  - Monotonicity in c
  - Scale invariance
  - Derivative accuracy
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.intensity_gamma import (
    MultiGammaParams,
    interval_survival,
    interval_survival_log,
    interval_survival_deriv,
    full_survival_probability,
    model_survival_at_pillars,
    check_scale_invariance,
)


# Standard test parameters
PARAMS_1G = MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[1.0])
PARAMS_2G = MultiGammaParams(a=1.0, gammas=[0.3, 0.2], lambdas=[0.8, 2.0])
PILLARS = [1.0, 3.0, 5.0, 10.0]


class TestMultiGammaParams:
    """Tests for MultiGammaParams container."""

    def test_valid_construction(self):
        """Test valid parameter construction."""
        p = MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[1.0])
        assert p.a == 1.0
        assert p.n_components == 1

    def test_invalid_a(self):
        """Test that a <= 0 raises assertion."""
        with pytest.raises(AssertionError):
            MultiGammaParams(a=0.0, gammas=[0.5], lambdas=[1.0])

    def test_invalid_gamma(self):
        """Test that gamma <= 0 raises assertion."""
        with pytest.raises(AssertionError):
            MultiGammaParams(a=1.0, gammas=[-0.1], lambdas=[1.0])

    def test_invalid_lambda(self):
        """Test that lambda <= 0 raises assertion."""
        with pytest.raises(AssertionError):
            MultiGammaParams(a=1.0, gammas=[0.5], lambdas=[0.0])

    def test_mismatched_lengths(self):
        """Test that mismatched gammas/lambdas raises assertion."""
        with pytest.raises(AssertionError):
            MultiGammaParams(a=1.0, gammas=[0.5, 0.3], lambdas=[1.0])

    def test_two_component(self):
        """Test two-component construction."""
        p = MultiGammaParams(a=1.0, gammas=[0.3, 0.2], lambdas=[0.8, 2.0])
        assert p.n_components == 2


class TestIntervalSurvival:
    """Tests for the interval survival formula."""

    def test_c_zero_gives_one(self):
        """Test that c=0 gives survival probability 1."""
        p = interval_survival(0.0, 1.0, PARAMS_1G)
        assert abs(p - 1.0) < 1e-12

    def test_range_zero_to_one(self):
        """Test that survival is in [0, 1]."""
        for c in [0.0, 0.1, 1.0, 5.0, 10.0]:
            p = interval_survival(c, 1.0, PARAMS_1G)
            assert 0.0 <= p <= 1.0, f"Survival {p} out of range for c={c}"

    def test_monotone_decreasing_in_c(self):
        """Test that survival is monotone decreasing in c."""
        c_values = np.linspace(0, 10, 50)
        p_values = [interval_survival(c, 1.0, PARAMS_1G) for c in c_values]
        assert all(p_values[i] >= p_values[i+1] for i in range(len(p_values)-1)), \
            "Survival not monotone decreasing in c"

    def test_monotone_decreasing_in_delta(self):
        """Test that survival is monotone decreasing in delta."""
        deltas = np.linspace(0.1, 5.0, 20)
        p_values = [interval_survival(1.0, d, PARAMS_1G) for d in deltas]
        assert all(p_values[i] >= p_values[i+1] for i in range(len(p_values)-1))

    def test_negative_c_raises(self):
        """Test that negative c raises ValueError."""
        with pytest.raises(ValueError):
            interval_survival(-0.1, 1.0, PARAMS_1G)

    def test_zero_delta_raises(self):
        """Test that zero delta raises ValueError."""
        with pytest.raises(ValueError):
            interval_survival(1.0, 0.0, PARAMS_1G)

    def test_formula_one_gamma(self):
        """Test formula against manual calculation for 1-gamma case."""
        c, delta = 1.0, 1.0
        a, gamma, lam = 1.0, 0.5, 1.0
        # p = exp(-a*c*delta) * (1 + c/lambda)^(-gamma*delta)
        expected = np.exp(-a * c * delta) * (1 + c / lam) ** (-gamma * delta)
        result = interval_survival(c, delta, PARAMS_1G)
        assert abs(result - expected) < 1e-12

    def test_formula_two_gamma(self):
        """Test formula against manual calculation for 2-gamma case."""
        c, delta = 0.5, 2.0
        params = PARAMS_2G
        expected = (
            np.exp(-params.a * c * delta) *
            np.prod((1 + c / params.lambdas) ** (-params.gammas * delta))
        )
        result = interval_survival(c, delta, params)
        assert abs(result - expected) < 1e-12

    def test_log_consistency(self):
        """Test that log survival is consistent with survival."""
        c, delta = 1.5, 2.0
        p = interval_survival(c, delta, PARAMS_1G)
        log_p = interval_survival_log(c, delta, PARAMS_1G)
        assert abs(np.log(p) - log_p) < 1e-12

    def test_large_c_approaches_zero(self):
        """Test that very large c gives near-zero survival."""
        p = interval_survival(1000.0, 1.0, PARAMS_1G)
        assert p < 1e-10

    def test_small_delta(self):
        """Test with very small delta."""
        p = interval_survival(1.0, 1e-6, PARAMS_1G)
        assert 0.0 < p <= 1.0
        assert p > 0.999  # Very short interval, high survival


class TestIntervalSurvivalDeriv:
    """Tests for the derivative of interval survival."""

    def test_derivative_negative(self):
        """Test that derivative is negative (survival decreasing in c)."""
        for c in [0.1, 1.0, 5.0]:
            dp = interval_survival_deriv(c, 1.0, PARAMS_1G)
            assert dp < 0, f"Derivative not negative at c={c}"

    def test_derivative_numerical(self):
        """Test derivative against numerical finite difference."""
        c, delta = 1.0, 1.0
        h = 1e-6
        p_plus = interval_survival(c + h, delta, PARAMS_1G)
        p_minus = interval_survival(c - h, delta, PARAMS_1G)
        numerical_deriv = (p_plus - p_minus) / (2 * h)
        analytical_deriv = interval_survival_deriv(c, delta, PARAMS_1G)
        assert abs(numerical_deriv - analytical_deriv) < 1e-8


class TestModelSurvivalAtPillars:
    """Tests for model survival probability computation."""

    def test_output_shape(self):
        """Test output shape."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q = model_survival_at_pillars(c_curve, PILLARS, PARAMS_1G)
        assert q.shape == (4,)

    def test_monotone_decreasing(self):
        """Test that survival is monotone decreasing."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q = model_survival_at_pillars(c_curve, PILLARS, PARAMS_1G)
        assert np.all(np.diff(q) < 0), "Survival not monotone decreasing"

    def test_range_zero_to_one(self):
        """Test that all survival probabilities are in (0, 1)."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q = model_survival_at_pillars(c_curve, PILLARS, PARAMS_1G)
        assert np.all(q > 0) and np.all(q < 1)

    def test_zero_intensity_gives_one(self):
        """Test that zero intensity gives survival = 1."""
        c_curve = np.zeros(4)
        q = model_survival_at_pillars(c_curve, PILLARS, PARAMS_1G)
        assert np.allclose(q, 1.0)

    def test_multiplicative_structure(self):
        """Test that Q(T_k) = Q(T_{k-1}) * p_k."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q = model_survival_at_pillars(c_curve, PILLARS, PARAMS_1G)

        # Verify multiplicative structure
        q_prev = 1.0
        T_prev = 0.0
        for k, T_k in enumerate(PILLARS):
            delta = T_k - T_prev
            p_k = interval_survival(c_curve[k], delta, PARAMS_1G)
            expected_q = q_prev * p_k
            assert abs(q[k] - expected_q) < 1e-12
            q_prev = q[k]
            T_prev = T_k


class TestScaleInvariance:
    """Tests for scale invariance property."""

    def test_scale_invariance_factor_2(self):
        """Test scale invariance with factor 2."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q_orig, q_scaled = check_scale_invariance(c_curve, PILLARS, PARAMS_1G, scale=2.0)
        assert np.allclose(q_orig, q_scaled, atol=1e-10), \
            f"Scale invariance failed: max diff = {np.max(np.abs(q_orig - q_scaled)):.2e}"

    def test_scale_invariance_factor_5(self):
        """Test scale invariance with factor 5."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q_orig, q_scaled = check_scale_invariance(c_curve, PILLARS, PARAMS_1G, scale=5.0)
        assert np.allclose(q_orig, q_scaled, atol=1e-10)

    def test_scale_invariance_two_gamma(self):
        """Test scale invariance for two-gamma specification."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q_orig, q_scaled = check_scale_invariance(c_curve, PILLARS, PARAMS_2G, scale=3.0)
        assert np.allclose(q_orig, q_scaled, atol=1e-10)

    def test_scale_invariance_small_scale(self):
        """Test scale invariance with scale < 1."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q_orig, q_scaled = check_scale_invariance(c_curve, PILLARS, PARAMS_1G, scale=0.5)
        assert np.allclose(q_orig, q_scaled, atol=1e-10)


class TestFullSurvivalProbability:
    """Tests for full survival probability at arbitrary maturities."""

    def test_at_pillar_matches_model(self):
        """Test that full_survival_probability matches model_survival_at_pillars at pillars."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q_pillars = model_survival_at_pillars(c_curve, PILLARS, PARAMS_1G)

        for k, T in enumerate(PILLARS):
            q_full = full_survival_probability(T, c_curve, PILLARS, PARAMS_1G)
            assert abs(q_full - q_pillars[k]) < 1e-12

    def test_at_zero_gives_one(self):
        """Test Q(0) = 1."""
        c_curve = np.array([0.5, 0.3, 0.2, 0.1])
        q = full_survival_probability(0.0, c_curve, PILLARS, PARAMS_1G)
        assert abs(q - 1.0) < 1e-12
