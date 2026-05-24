"""
test_data_loader.py
===================
Tests for the data_loader module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import pytest

from src.data_loader import (
    generate_synthetic_cds_spreads,
    load_portfolio_metadata,
    discount_factor,
    discount_factors,
    load_all_data,
    CDS_PILLARS,
    N_NAMES,
    RECOVERY_RATE,
    FLAT_RATE,
)


class TestGenerateSyntheticCDSSpreads:
    """Tests for synthetic CDS spread generation."""

    def test_output_shape(self):
        """Test that output has correct shape."""
        df = generate_synthetic_cds_spreads(n_names=10, pillars=[1.0, 3.0, 5.0, 10.0])
        assert len(df) == 10
        assert "name" in df.columns
        assert "spread_1Y_bps" in df.columns
        assert "spread_5Y_bps" in df.columns

    def test_positive_spreads(self):
        """Test that all spreads are positive."""
        df = generate_synthetic_cds_spreads(n_names=50)
        spread_cols = [c for c in df.columns if "spread" in c]
        for col in spread_cols:
            assert (df[col] > 0).all(), f"Non-positive spreads in {col}"

    def test_upward_sloping_term_structure(self):
        """Test that term structure is upward sloping (sorted)."""
        df = generate_synthetic_cds_spreads(n_names=20, pillars=[1.0, 3.0, 5.0, 10.0])
        for _, row in df.iterrows():
            spreads = [row[f"spread_{int(T)}Y_bps"] for T in [1.0, 3.0, 5.0, 10.0]]
            assert spreads == sorted(spreads), f"Non-monotone spreads for {row['name']}"

    def test_reproducibility(self):
        """Test that same seed gives same results."""
        df1 = generate_synthetic_cds_spreads(n_names=10, seed=42)
        df2 = generate_synthetic_cds_spreads(n_names=10, seed=42)
        pd.testing.assert_frame_equal(df1, df2)

    def test_different_seeds(self):
        """Test that different seeds give different results."""
        df1 = generate_synthetic_cds_spreads(n_names=10, seed=42)
        df2 = generate_synthetic_cds_spreads(n_names=10, seed=99)
        assert not df1["spread_5Y_bps"].equals(df2["spread_5Y_bps"])

    def test_spread_range(self):
        """Test that spreads are within specified range."""
        df = generate_synthetic_cds_spreads(
            n_names=100, spread_range_bps=(20.0, 300.0)
        )
        # 5Y spreads should be roughly in range (with slope factor)
        assert df["spread_5Y_bps"].min() > 0
        assert df["spread_5Y_bps"].max() < 1000  # Reasonable upper bound

    def test_single_name(self):
        """Test with single name."""
        df = generate_synthetic_cds_spreads(n_names=1)
        assert len(df) == 1

    def test_single_pillar(self):
        """Test with single pillar."""
        df = generate_synthetic_cds_spreads(n_names=5, pillars=[5.0])
        assert "spread_5Y_bps" in df.columns


class TestLoadPortfolioMetadata:
    """Tests for portfolio metadata loading."""

    def test_output_shape(self):
        """Test output shape."""
        df = load_portfolio_metadata(n_names=10)
        assert len(df) == 10
        assert set(df.columns) == {"name", "recovery", "notional"}

    def test_recovery_rate(self):
        """Test recovery rate is set correctly."""
        df = load_portfolio_metadata(n_names=5, recovery_rate=0.4)
        assert (df["recovery"] == 0.4).all()

    def test_equal_notionals(self):
        """Test that notionals sum to 1."""
        n = 125
        df = load_portfolio_metadata(n_names=n, notional=1.0/n)
        assert abs(df["notional"].sum() - 1.0) < 1e-10

    def test_name_format(self):
        """Test name format."""
        df = load_portfolio_metadata(n_names=3)
        assert df["name"].tolist() == ["NAME_000", "NAME_001", "NAME_002"]


class TestDiscountFactor:
    """Tests for discount factor computation."""

    def test_zero_maturity(self):
        """Test P(0) = 1."""
        assert discount_factor(0.0) == 1.0

    def test_positive_rate(self):
        """Test P(T) < 1 for T > 0 and rate > 0."""
        assert discount_factor(5.0, rate=0.05) < 1.0

    def test_zero_rate(self):
        """Test P(T) = 1 for zero rate."""
        assert discount_factor(5.0, rate=0.0) == 1.0

    def test_formula(self):
        """Test exact formula P(T) = exp(-r*T)."""
        T, r = 5.0, 0.05
        expected = np.exp(-r * T)
        assert abs(discount_factor(T, r) - expected) < 1e-15

    def test_vectorized(self):
        """Test vectorized discount factors."""
        maturities = [1.0, 3.0, 5.0, 10.0]
        dfs = discount_factors(maturities, rate=0.05)
        assert len(dfs) == 4
        assert np.all(np.diff(dfs) < 0)  # Decreasing with maturity

    def test_discount_factors_shape(self):
        """Test output shape of vectorized function."""
        dfs = discount_factors([1.0, 2.0, 3.0])
        assert dfs.shape == (3,)


class TestLoadAllData:
    """Tests for the main data loading function."""

    def test_output_keys(self):
        """Test that all required keys are present."""
        data = load_all_data(n_names=10)
        required_keys = [
            "cds_spreads", "portfolio", "pillars",
            "discount_factors", "recovery_rate", "flat_rate",
            "pricing_date", "n_names"
        ]
        for key in required_keys:
            assert key in data, f"Missing key: {key}"

    def test_consistency(self):
        """Test that data is internally consistent."""
        data = load_all_data(n_names=20)
        assert len(data["cds_spreads"]) == 20
        assert len(data["portfolio"]) == 20
        assert len(data["discount_factors"]) == len(data["pillars"])

    def test_discount_factors_decreasing(self):
        """Test that discount factors are decreasing."""
        data = load_all_data()
        dfs = data["discount_factors"]
        assert np.all(np.diff(dfs) < 0)
