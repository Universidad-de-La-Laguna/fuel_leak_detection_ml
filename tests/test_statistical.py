"""Tests for statistical evaluation functions: bootstrap CI, model comparison."""

import numpy as np
import pytest

from fuel_leak_detection_ml.evaluation import (
    bootstrap_ci,
    compare_models,
    compare_all_models,
)


class TestBootstrapCI:
    """Tests for bootstrap_ci()."""

    def test_returns_required_keys(self):
        result = bootstrap_ci([1.0, 2.0, 3.0, 4.0, 5.0], random_state=42)
        assert set(result.keys()) == {'mean', 'std', 'ci_lower', 'ci_upper'}

    def test_mean_is_correct(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = bootstrap_ci(values, random_state=42)
        assert result['mean'] == pytest.approx(3.0)

    def test_ci_contains_mean(self):
        values = np.random.RandomState(42).normal(10, 1, 100).tolist()
        result = bootstrap_ci(values, random_state=42)
        assert result['ci_lower'] <= result['mean'] <= result['ci_upper']

    def test_wider_ci_with_more_variance(self):
        low_var = bootstrap_ci([5.0, 5.1, 4.9, 5.0, 5.1] * 10, random_state=42)
        high_var = bootstrap_ci([1.0, 9.0, 2.0, 8.0, 3.0] * 10, random_state=42)
        assert high_var['ci_upper'] - high_var['ci_lower'] > low_var['ci_upper'] - low_var['ci_lower']

    def test_reproducibility(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        r1 = bootstrap_ci(values, random_state=123)
        r2 = bootstrap_ci(values, random_state=123)
        assert r1 == r2

    def test_custom_statistic(self):
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        result = bootstrap_ci(values, statistic=np.median, random_state=42)
        assert result['mean'] == pytest.approx(3.0)  # median of [1,2,3,4,5]

    def test_single_value(self):
        result = bootstrap_ci([5.0], random_state=42)
        assert result['mean'] == 5.0
        assert result['std'] == 0.0


class TestCompareModels:
    """Tests for compare_models()."""

    def test_returns_required_keys(self):
        a = [0.1, 0.2, 0.15, 0.3, 0.1]
        b = [0.5, 0.6, 0.55, 0.7, 0.5]
        result = compare_models(a, b)
        assert set(result.keys()) == {'statistic', 'p_value', 'significant_at_005', 'mean_diff', 'effect_size'}

    def test_identical_models_not_significant(self):
        a = [0.1, 0.2, 0.15, 0.3, 0.1, 0.25, 0.18, 0.22, 0.13, 0.27]
        result = compare_models(a, a, test='wilcoxon')
        assert result['p_value'] == 1.0
        assert result['significant_at_005'] is False

    def test_clearly_different_models_significant(self):
        rng = np.random.RandomState(42)
        a = rng.normal(0.1, 0.02, 30)
        b = rng.normal(0.5, 0.02, 30)
        result = compare_models(a, b, test='wilcoxon')
        assert result['p_value'] < 0.05
        assert result['significant_at_005'] is True

    def test_paired_ttest(self):
        rng = np.random.RandomState(42)
        a = rng.normal(0.1, 0.02, 30)
        b = rng.normal(0.5, 0.02, 30)
        result = compare_models(a, b, test='paired_ttest')
        assert result['p_value'] < 0.05

    def test_different_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            compare_models([1, 2, 3], [1, 2])

    def test_unknown_test_raises(self):
        with pytest.raises(ValueError, match="Unknown test"):
            compare_models([1, 2], [3, 4], test='invalid')

    def test_effect_size_sign(self):
        a = [0.1, 0.2, 0.15]
        b = [0.5, 0.6, 0.55]
        result = compare_models(a, b)
        assert result['mean_diff'] < 0  # a < b, so diff is negative
        assert result['effect_size'] < 0


class TestCompareAllModels:
    """Tests for compare_all_models() Friedman test."""

    def test_returns_required_keys(self):
        rng = np.random.RandomState(42)
        errors = {
            'Model A': rng.normal(0.1, 0.02, 20),
            'Model B': rng.normal(0.3, 0.02, 20),
            'Model C': rng.normal(0.5, 0.02, 20),
        }
        result = compare_all_models(errors)
        assert set(result.keys()) == {'statistic', 'p_value', 'significant_at_005', 'model_names', 'mean_ranks'}

    def test_clearly_different_models(self):
        rng = np.random.RandomState(42)
        errors = {
            'Good': rng.normal(0.05, 0.01, 20),
            'Medium': rng.normal(0.3, 0.01, 20),
            'Bad': rng.normal(0.8, 0.01, 20),
        }
        result = compare_all_models(errors)
        assert result['significant_at_005'] is True
        # Good model should have lowest mean rank (rank 1 = best)
        assert result['mean_ranks']['Good'] < result['mean_ranks']['Bad']

    def test_fewer_than_3_models_raises(self):
        with pytest.raises(ValueError, match="at least 3"):
            compare_all_models({'A': [1, 2], 'B': [3, 4]})

    def test_different_lengths_raises(self):
        with pytest.raises(ValueError, match="same length"):
            compare_all_models({'A': [1, 2], 'B': [3, 4], 'C': [5]})

    def test_mean_ranks_sum(self):
        """Mean ranks across models should sum to (n_models+1)/2 * n_models for each sample."""
        rng = np.random.RandomState(42)
        errors = {
            'A': rng.normal(0.1, 0.1, 20),
            'B': rng.normal(0.3, 0.1, 20),
            'C': rng.normal(0.5, 0.1, 20),
        }
        result = compare_all_models(errors)
        rank_sum = sum(result['mean_ranks'].values())
        # Mean ranks should sum to 1+2+3=6
        assert rank_sum == pytest.approx(6.0, abs=0.01)
