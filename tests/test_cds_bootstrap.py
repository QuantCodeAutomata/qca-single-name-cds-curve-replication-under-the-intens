"""
test_cds_bootstrap.py
=====================
Tests for the CDS bootstrap module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.cds_bootstrap import (
    bootstrap_survival_curve,
    bootstrap_all_names,
    interpolate_survival,
)
from src.data_loader import generate_synthetic_cds_spreads


PILLARS = [1.0, 3.0, 5.0, 10.0]
FLAT_RATE = 0.05
RECOVERY = 0.40


class TestBootstrapSurvivalCurve:
    """Tests for single-name survival curve bootstrap."""

    def test_output_shape(self):
        """Test output shape."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, RECOVERY)
        assert h.shape == (4,)
        assert q.shape == (4,)

    def test_positive_hazard_rates(self):
        """Test that hazard rates are positive."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, RECOVERY)
        assert np.all(h > 0)

    def test_survival_in_range(self):
        """Test that survival probabilities are in (0, 1)."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, RECOVERY)
        assert np.all(q > 0) and np.all(q < 1)

    def test_monotone_decreasing_survival(self):
        """Test that survival is monotone decreasing."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, RECOVERY)
        assert np.all(np.diff(q) < 0)

    def test_higher_spread_lower_survival(self):
        """Test that higher spreads give lower survival probabilities."""
        spreads_low = np.array([20.0, 30.0, 40.0, 50.0])
        spreads_high = np.array([100.0, 150.0, 200.0, 250.0])
        _, q_low = bootstrap_survival_curve(spreads_low, PILLARS, FLAT_RATE, RECOVERY)
        _, q_high = bootstrap_survival_curve(spreads_high, PILLARS, FLAT_RATE, RECOVERY)
        assert np.all(q_low > q_high)

    def test_mismatched_lengths_raises(self):
        """Test that mismatched spreads/pillars raises assertion."""
        spreads = np.array([50.0, 80.0, 100.0])  # 3 spreads, 4 pillars
        with pytest.raises(AssertionError):
            bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, RECOVERY)

    def test_single_pillar(self):
        """Test with single pillar."""
        spreads = np.array([100.0])
        h, q = bootstrap_survival_curve(spreads, [5.0], FLAT_RATE, RECOVERY)
        assert h.shape == (1,)
        assert q.shape == (1,)
        assert 0 < q[0] < 1

    def test_zero_recovery(self):
        """Test with zero recovery."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, recovery=0.0)
        assert np.all(q > 0) and np.all(q < 1)

    def test_high_recovery(self):
        """Test with high recovery (0.8)."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, recovery=0.8)
        assert np.all(q > 0) and np.all(q < 1)


class TestBootstrapAllNames:
    """Tests for portfolio-level bootstrap."""

    def test_output_type(self):
        """Test output is a dictionary."""
        df = generate_synthetic_cds_spreads(n_names=10, pillars=PILLARS)
        result = bootstrap_all_names(df, PILLARS, FLAT_RATE, RECOVERY)
        assert isinstance(result, dict)

    def test_all_names_bootstrapped(self):
        """Test that all valid names are bootstrapped."""
        df = generate_synthetic_cds_spreads(n_names=20, pillars=PILLARS)
        result = bootstrap_all_names(df, PILLARS, FLAT_RATE, RECOVERY)
        # Most names should be bootstrapped (some may fail monotonicity check)
        assert len(result) >= 15

    def test_survival_values_valid(self):
        """Test that all survival values are valid."""
        df = generate_synthetic_cds_spreads(n_names=10, pillars=PILLARS)
        result = bootstrap_all_names(df, PILLARS, FLAT_RATE, RECOVERY)
        for name, q in result.items():
            assert np.all(q > 0), f"Non-positive survival for {name}"
            assert np.all(q < 1), f"Survival >= 1 for {name}"
            assert np.all(np.diff(q) < 0), f"Non-monotone survival for {name}"


class TestInterpolateSurvival:
    """Tests for survival probability interpolation."""

    def _get_bootstrap(self):
        """Helper to get bootstrapped curve."""
        spreads = np.array([50.0, 80.0, 100.0, 120.0])
        h, q = bootstrap_survival_curve(spreads, PILLARS, FLAT_RATE, RECOVERY)
        return h, q

    def test_at_pillar_matches(self):
        """Test that interpolation at pillar matches bootstrapped value."""
        h, q = self._get_bootstrap()
        for k, T in enumerate(PILLARS):
            q_interp = interpolate_survival(T, PILLARS, q, h)
            assert abs(q_interp - q[k]) < 1e-10

    def test_at_zero_gives_one(self):
        """Test Q(0) = 1."""
        h, q = self._get_bootstrap()
        q_0 = interpolate_survival(0.0, PILLARS, q, h)
        assert abs(q_0 - 1.0) < 1e-10

    def test_between_pillars(self):
        """Test interpolation between pillars."""
        h, q = self._get_bootstrap()
        # Between 1Y and 3Y
        q_2y = interpolate_survival(2.0, PILLARS, q, h)
        assert q[0] > q_2y > q[1], \
            f"Interpolated value {q_2y} not between {q[0]} and {q[1]}"

    def test_extrapolation(self):
        """Test extrapolation beyond last pillar."""
        h, q = self._get_bootstrap()
        q_15y = interpolate_survival(15.0, PILLARS, q, h)
        assert 0 < q_15y < q[-1]
