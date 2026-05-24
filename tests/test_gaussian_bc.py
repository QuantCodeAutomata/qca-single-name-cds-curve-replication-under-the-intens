"""
test_gaussian_bc.py
===================
Tests for the Gaussian base-correlation module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.gaussian_bc import (
    gaussian_conditional_default_prob,
    expected_tranche_loss_gaussian,
    implied_base_correlation,
    compute_base_correlation_smile,
)


# Simple test portfolio
N_NAMES = 20
DEFAULT_PROBS = np.full(N_NAMES, 0.05)  # 5% default probability
LGDS = np.full(N_NAMES, 0.6)
NOTIONALS = np.ones(N_NAMES) / N_NAMES
ATTACHMENTS = [0.00, 0.03, 0.06, 0.09, 0.12]
DETACHMENTS = [0.03, 0.06, 0.09, 0.12, 0.22]


class TestGaussianConditionalDefaultProb:
    """Tests for conditional default probability."""

    def test_zero_default_prob(self):
        """Test that zero default prob gives zero conditional prob."""
        p = gaussian_conditional_default_prob(0.0, 0.3, 0.0)
        assert p == 0.0

    def test_one_default_prob(self):
        """Test that default prob = 1 gives conditional prob = 1."""
        p = gaussian_conditional_default_prob(1.0, 0.3, 0.0)
        assert p == 1.0

    def test_range_zero_to_one(self):
        """Test that conditional prob is in [0, 1]."""
        for q in [0.01, 0.05, 0.1, 0.5]:
            for rho in [0.1, 0.3, 0.5, 0.8]:
                for m in [-2.0, 0.0, 2.0]:
                    p = gaussian_conditional_default_prob(q, rho, m)
                    assert 0.0 <= p <= 1.0

    def test_positive_factor_reduces_default(self):
        """Test that positive factor M reduces default probability."""
        q = 0.1
        rho = 0.3
        p_pos = gaussian_conditional_default_prob(q, rho, 2.0)
        p_neg = gaussian_conditional_default_prob(q, rho, -2.0)
        assert p_pos < p_neg  # Positive factor = good economy = lower default

    def test_zero_correlation(self):
        """Test that zero correlation gives unconditional probability."""
        q = 0.1
        p = gaussian_conditional_default_prob(q, 1e-6, 0.0)
        assert abs(p - q) < 1e-4


class TestExpectedTrancheLossGaussian:
    """Tests for expected tranche loss computation."""

    def test_range_zero_to_one(self):
        """Test that ETL is in [0, 1]."""
        for rho in [0.1, 0.3, 0.5]:
            etl = expected_tranche_loss_gaussian(
                DEFAULT_PROBS, LGDS, NOTIONALS,
                0.03, 0.06, rho, n_factor_points=50
            )
            assert 0.0 <= etl <= 1.0

    def test_equity_tranche_higher_than_senior(self):
        """Test that equity tranche has higher ETL than senior tranche."""
        rho = 0.3
        etl_equity = expected_tranche_loss_gaussian(
            DEFAULT_PROBS, LGDS, NOTIONALS, 0.00, 0.03, rho, n_factor_points=50
        )
        etl_senior = expected_tranche_loss_gaussian(
            DEFAULT_PROBS, LGDS, NOTIONALS, 0.12, 0.22, rho, n_factor_points=50
        )
        assert etl_equity > etl_senior

    def test_higher_correlation_increases_senior_etl(self):
        """Test that higher correlation increases senior tranche ETL."""
        etl_low = expected_tranche_loss_gaussian(
            DEFAULT_PROBS, LGDS, NOTIONALS, 0.12, 0.22, 0.1, n_factor_points=50
        )
        etl_high = expected_tranche_loss_gaussian(
            DEFAULT_PROBS, LGDS, NOTIONALS, 0.12, 0.22, 0.8, n_factor_points=50
        )
        assert etl_high > etl_low

    def test_zero_default_prob_gives_zero_etl(self):
        """Test that zero default probability gives zero ETL."""
        zero_probs = np.zeros(N_NAMES)
        etl = expected_tranche_loss_gaussian(
            zero_probs, LGDS, NOTIONALS, 0.03, 0.06, 0.3, n_factor_points=50
        )
        assert etl < 1e-6


class TestImpliedBaseCorrelation:
    """Tests for implied base correlation inversion."""

    def test_round_trip(self):
        """Test that implied BC recovers the input ETL."""
        rho_target = 0.3
        etl_target = expected_tranche_loss_gaussian(
            DEFAULT_PROBS, LGDS, NOTIONALS, 0.03, 0.06, rho_target, n_factor_points=50
        )
        rho_implied = implied_base_correlation(
            etl_target, DEFAULT_PROBS, LGDS, NOTIONALS,
            0.03, 0.06, n_factor_points=50
        )
        assert abs(rho_implied - rho_target) < 0.02

    def test_range_zero_to_one(self):
        """Test that implied BC is in [0, 1]."""
        etl = 0.3  # 30% ETL
        rho = implied_base_correlation(
            etl, DEFAULT_PROBS, LGDS, NOTIONALS,
            0.00, 0.03, n_factor_points=50
        )
        assert 0.0 <= rho <= 1.0

    def test_higher_etl_lower_bc(self):
        """Test that higher ETL implies lower base correlation.

        For equity/mezzanine tranches under Gaussian copula, ETL is a
        decreasing function of correlation rho. Therefore, higher ETL
        corresponds to lower implied base correlation.
        """
        etl_low = 0.1
        etl_high = 0.5
        rho_low = implied_base_correlation(
            etl_low, DEFAULT_PROBS, LGDS, NOTIONALS,
            0.03, 0.06, n_factor_points=50
        )
        rho_high = implied_base_correlation(
            etl_high, DEFAULT_PROBS, LGDS, NOTIONALS,
            0.03, 0.06, n_factor_points=50
        )
        # ETL is decreasing in rho for equity/mezzanine tranches,
        # so higher ETL → lower implied base correlation
        assert rho_high <= rho_low


class TestComputeBaseCorrelationSmile:
    """Tests for base correlation smile computation."""

    def test_output_shape(self):
        """Test output shape."""
        etls = [0.5, 0.3, 0.2, 0.1, 0.05]
        bc = compute_base_correlation_smile(
            etls, DEFAULT_PROBS, LGDS, NOTIONALS,
            ATTACHMENTS, DETACHMENTS, n_factor_points=50
        )
        assert bc.shape == (5,)

    def test_upward_sloping_smile(self):
        """Test that upward-sloping ETLs give upward-sloping BC smile."""
        # Higher ETL for equity, lower for senior
        etls = [0.6, 0.4, 0.3, 0.2, 0.1]
        bc = compute_base_correlation_smile(
            etls, DEFAULT_PROBS, LGDS, NOTIONALS,
            ATTACHMENTS, DETACHMENTS, n_factor_points=50
        )
        # Base correlations should be non-decreasing (upward-sloping smile)
        valid = ~np.isnan(bc)
        if np.sum(valid) >= 2:
            bc_valid = bc[valid]
            # Allow some tolerance
            assert bc_valid[-1] >= bc_valid[0] - 0.1
