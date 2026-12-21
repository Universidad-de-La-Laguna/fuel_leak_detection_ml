"""Tests for compliance_days metric and pairwise_holm_correction (added in v1.0.2)."""

import numpy as np
import pytest

from fuel_leak_detection_ml import compliance_days, pairwise_holm_correction


class TestComplianceDays:
    def test_always_below_threshold_returns_1(self):
        err = np.full(14, 0.01)
        assert compliance_days(err) == 1

    def test_always_above_threshold_returns_penalty(self):
        err = np.full(14, 0.10)
        assert compliance_days(err) == 15

    def test_drops_at_day_5_and_stays(self):
        err = np.array([0.4, 0.2, 0.1, 0.06, 0.04, 0.03, 0.02,
                        0.01, 0.01, 0.00, 0.00, 0.00, 0.00, 0.00])
        assert compliance_days(err) == 5

    def test_oscillates_returns_first_stable(self):
        # Below at day 5 but rises at day 6 → first stable from day 10.
        err = np.array([0.4, 0.2, 0.1, 0.08, 0.04, 0.06, 0.07,
                        0.06, 0.05, 0.03, 0.02, 0.01, 0.01, 0.01])
        assert compliance_days(err) == 10

    def test_only_day_14_compliant(self):
        err = np.array([0.5] * 13 + [0.01])
        assert compliance_days(err) == 14

    def test_threshold_parameter_respected(self):
        err = np.full(14, 0.04)
        assert compliance_days(err, threshold=0.05) == 1
        assert compliance_days(err, threshold=0.03) == 15

    def test_wrong_length_raises(self):
        with pytest.raises(ValueError):
            compliance_days(np.zeros(10))

    def test_accepts_list_input(self):
        err = [0.5] * 7 + [0.01] * 7
        assert compliance_days(err) == 8

    def test_custom_detection_deadline(self):
        err = np.full(20, 0.01)
        assert compliance_days(err, detection_deadline=20) == 1
        err_bad = np.full(20, 0.10)
        assert compliance_days(err_bad, detection_deadline=20) == 21


class TestPairwiseHolmCorrection:
    def test_empty_input(self):
        r = pairwise_holm_correction([])
        assert r["n_significant"] == 0
        assert len(r["p_holm"]) == 0

    def test_single_pvalue(self):
        r = pairwise_holm_correction([0.001])
        assert r["n_significant"] == 1
        assert r["p_holm"][0] == pytest.approx(0.001)

    def test_holm_correction_known_example(self):
        # Holm with 4 raw p-values:
        # sorted: 0.001, 0.005, 0.04, 0.20
        # adj    = min-cumulative of (n - i) * p:
        # 4*0.001=0.004, 3*0.005=0.015, 2*0.04=0.08, 1*0.20=0.20
        # All increasing -> stay as-is
        r = pairwise_holm_correction([0.001, 0.04, 0.20, 0.005])
        # In input order: 0.001, 0.04, 0.20, 0.005
        # Sorted indices: [0, 3, 1, 2]
        # adjusted (sorted): 0.004, 0.015, 0.08, 0.20
        # Map back to original order: [0.004, 0.08, 0.20, 0.015]
        expected = np.array([0.004, 0.08, 0.20, 0.015])
        assert r["p_holm"] == pytest.approx(expected, abs=1e-9)
        # n_significant: how many < 0.05? 0.004, 0.08 (no), 0.20 (no), 0.015 → 2
        assert r["n_significant"] == 2

    def test_alpha_parameter(self):
        # Same input but stricter alpha
        r = pairwise_holm_correction([0.001, 0.04, 0.20, 0.005], alpha=0.001)
        assert r["n_significant"] == 0

    def test_holm_monotone_when_sorted(self):
        rng = np.random.default_rng(42)
        ps = rng.uniform(0, 1, 30)
        r = pairwise_holm_correction(ps)
        sorted_idx = np.argsort(ps)
        sorted_holm = r["p_holm"][sorted_idx]
        # Holm-adjusted is non-decreasing when sorted by raw p
        for i in range(len(sorted_holm) - 1):
            assert sorted_holm[i] <= sorted_holm[i + 1] + 1e-9

    def test_holm_clips_to_one(self):
        # Many large p-values; products would exceed 1
        r = pairwise_holm_correction([0.6, 0.7, 0.8])
        assert (r["p_holm"] <= 1.0).all()
