"""Tests for repeated_evaluation and leave_one_tank_out."""

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml.evaluation import repeated_evaluation, leave_one_tank_out


FAST_MODELS = {'Naive Bayes': {'model': GaussianNB, 'grid': {}}}


class TestRepeatedEvaluation:
    def test_returns_summary_dataframe(self, seq_file_path):
        result = repeated_evaluation(
            seq_file_path, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5], n_repeats=2, random_state=42,
        )
        assert isinstance(result['summary'], pd.DataFrame)
        assert len(result['summary']) == 1  # 1 model x 1 win_size

    def test_summary_has_expected_columns(self, seq_file_path):
        result = repeated_evaluation(
            seq_file_path, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5], n_repeats=2, random_state=42,
        )
        for col in ['model', 'win_size', 'mean_MAE', 'std_MAE', 'mean_MALE', 'std_MALE', 'n_runs']:
            assert col in result['summary'].columns

    def test_per_run_has_n_repeats_entries(self, seq_file_path):
        result = repeated_evaluation(
            seq_file_path, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5], n_repeats=3, random_state=42,
        )
        assert len(result['per_run']) == 3

    def test_different_seeds_produce_different_results(self, seq_file_path):
        result = repeated_evaluation(
            seq_file_path, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5], n_repeats=3, random_state=42,
        )
        maes = [np.mean(run[('Naive Bayes', 5)]['MAE']) for run in result['per_run']]
        # With 3 different seeds, at least 2 should differ
        assert len(set(round(m, 10) for m in maes)) >= 2

    def test_std_is_nonnegative(self, seq_file_path):
        result = repeated_evaluation(
            seq_file_path, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5], n_repeats=3, random_state=42,
        )
        assert (result['summary']['std_MAE'] >= 0).all()
        assert (result['summary']['std_MALE'] >= 0).all()

    def test_multiple_win_sizes(self, seq_file_path):
        result = repeated_evaluation(
            seq_file_path, 'constant', 'variation', FAST_MODELS,
            win_sizes=[3, 5], n_repeats=2, random_state=42,
        )
        assert len(result['summary']) == 2  # 1 model x 2 win_sizes


class TestLeaveOneTankOut:
    def test_returns_summary(self, synthetic_tanks):
        result = leave_one_tank_out(
            synthetic_tanks, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5],
        )
        assert isinstance(result['summary'], pd.DataFrame)
        assert result['n_tanks'] == len(synthetic_tanks)

    def test_n_folds_equals_n_tanks(self, synthetic_tanks):
        result = leave_one_tank_out(
            synthetic_tanks, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5],
        )
        assert len(result['per_fold']) == len(synthetic_tanks)

    def test_summary_has_expected_columns(self, synthetic_tanks):
        result = leave_one_tank_out(
            synthetic_tanks, 'constant', 'variation', FAST_MODELS,
            win_sizes=[5],
        )
        for col in ['model', 'win_size', 'mean_MAE', 'std_MAE', 'mean_MALE', 'std_MALE']:
            assert col in result['summary'].columns
