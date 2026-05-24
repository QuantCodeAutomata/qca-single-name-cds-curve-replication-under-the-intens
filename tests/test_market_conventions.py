"""
test_market_conventions.py
==========================
Tests for the market_conventions module.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pytest

from src.market_conventions import (
    generate_payment_schedule,
    tranche_loss,
    tranche_loss_vectorized,
    CDX_ATTACHMENTS,
    CDX_DETACHMENTS,
    CDX_TRANCHE_NAMES,
)


class TestGeneratePaymentSchedule:
    """Tests for payment schedule generation."""

    def test_quarterly_5y(self):
        """Test quarterly payments for 5Y maturity."""
        schedule = generate_payment_schedule(5.0, freq=0.25)
        assert len(schedule) == 20
        assert abs(schedule[-1] - 5.0) < 1e-10

    def test_annual_5y(self):
        """Test annual payments for 5Y maturity."""
        schedule = generate_payment_schedule(5.0, freq=1.0)
        assert len(schedule) == 5
        assert abs(schedule[-1] - 5.0) < 1e-10

    def test_starts_at_freq(self):
        """Test that schedule starts at freq."""
        schedule = generate_payment_schedule(5.0, freq=0.25)
        assert abs(schedule[0] - 0.25) < 1e-10

    def test_monotone_increasing(self):
        """Test that schedule is monotone increasing."""
        schedule = generate_payment_schedule(5.0, freq=0.25)
        assert np.all(np.diff(schedule) > 0)


class TestTrancheLoss:
    """Tests for tranche loss computation."""

    def test_no_loss_below_attachment(self):
        """Test zero tranche loss when portfolio loss < attachment."""
        tl = tranche_loss(0.01, 0.03, 0.06)
        assert tl == 0.0

    def test_full_loss_above_detachment(self):
        """Test full tranche loss when portfolio loss > detachment."""
        tl = tranche_loss(0.10, 0.03, 0.06)
        assert abs(tl - 1.0) < 1e-10

    def test_partial_loss(self):
        """Test partial tranche loss."""
        # Portfolio loss = 4.5%, attachment = 3%, detachment = 6%
        # Tranche loss = (4.5% - 3%) / (6% - 3%) = 1.5% / 3% = 0.5
        tl = tranche_loss(0.045, 0.03, 0.06)
        assert abs(tl - 0.5) < 1e-10

    def test_range_zero_to_one(self):
        """Test that tranche loss is in [0, 1]."""
        for portfolio_loss in np.linspace(0, 0.5, 20):
            tl = tranche_loss(portfolio_loss, 0.03, 0.06)
            assert 0.0 <= tl <= 1.0

    def test_invalid_attachment_detachment(self):
        """Test that attachment >= detachment raises ValueError."""
        with pytest.raises(ValueError):
            tranche_loss(0.05, 0.06, 0.03)

    def test_equity_tranche(self):
        """Test equity tranche [0%, 3%]."""
        # Portfolio loss = 1.5% => tranche loss = 1.5% / 3% = 0.5
        tl = tranche_loss(0.015, 0.00, 0.03)
        assert abs(tl - 0.5) < 1e-10

    def test_vectorized_consistency(self):
        """Test that vectorized version matches scalar version."""
        portfolio_losses = np.array([0.01, 0.03, 0.05, 0.07, 0.10])
        att, det = 0.03, 0.06

        scalar_results = [tranche_loss(l, att, det) for l in portfolio_losses]
        vector_results = tranche_loss_vectorized(portfolio_losses, att, det)

        assert np.allclose(scalar_results, vector_results)


class TestCDXDefinitions:
    """Tests for CDX tranche definitions."""

    def test_attachments_sorted(self):
        """Test that attachments are sorted."""
        assert CDX_ATTACHMENTS == sorted(CDX_ATTACHMENTS)

    def test_detachments_sorted(self):
        """Test that detachments are sorted."""
        assert CDX_DETACHMENTS == sorted(CDX_DETACHMENTS)

    def test_attachment_detachment_consistency(self):
        """Test that each attachment < detachment."""
        for att, det in zip(CDX_ATTACHMENTS, CDX_DETACHMENTS):
            assert att < det

    def test_contiguous_tranches(self):
        """Test that tranches are contiguous (each detachment = next attachment)."""
        for k in range(len(CDX_DETACHMENTS) - 1):
            assert abs(CDX_DETACHMENTS[k] - CDX_ATTACHMENTS[k+1]) < 1e-10

    def test_five_tranches(self):
        """Test that there are 5 standard CDX tranches."""
        assert len(CDX_ATTACHMENTS) == 5
        assert len(CDX_DETACHMENTS) == 5
        assert len(CDX_TRANCHE_NAMES) == 5

    def test_equity_tranche(self):
        """Test equity tranche is [0%, 3%]."""
        assert CDX_ATTACHMENTS[0] == 0.00
        assert CDX_DETACHMENTS[0] == 0.03

    def test_senior_tranche(self):
        """Test senior tranche is [12%, 22%]."""
        assert CDX_ATTACHMENTS[-1] == 0.12
        assert CDX_DETACHMENTS[-1] == 0.22
