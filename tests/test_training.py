"""Integration tests for the training pipeline.

Uses only Naive Bayes to keep tests fast (~seconds, not minutes).
"""

import os

import pytest
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml.training import (
    train_test_splits,
    train_test_models,
    training,
)
from fuel_leak_detection_ml.persistence import _load_model


# Minimal model_data: only Naive Bayes (fastest)
FAST_MODEL_DATA = {
    'Naive Bayes': {
        'model': GaussianNB,
        'grid': {},
    },
}

RS = 42  # random_state for all tests


class TestTrainTestSplits:
    """Tests for train_test_splits()."""

    def test_returns_dict_keyed_by_win_size(self, seq_file_path):
        win_sizes = [3, 5]
        splits = train_test_splits(seq_file_path, 'constant', 'variation', win_sizes, random_state=RS)
        assert isinstance(splits, dict)
        assert set(splits.keys()) == {3, 5}

    def test_split_tuple_has_eight_elements(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        assert len(splits[5]) == 8

    def test_x_train_is_2d_array(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        X_train = splits[5][0]
        assert X_train.ndim == 2

    def test_x_train_columns_match_window(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        X_train = splits[5][0]
        assert X_train.shape[1] == 5

    def test_y_train_has_binary_labels(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        y_train = splits[5][1]
        assert all(label in (0, 1) for label in y_train)

    def test_test_sets_are_non_empty(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        tests_bin = splits[5][6]
        tests_no_bin = splits[5][7]
        assert len(tests_bin) > 0
        assert len(tests_no_bin) > 0
        assert len(tests_bin) == len(tests_no_bin)

    def test_variable_leak_type(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'variable', 'variation', [5], random_state=RS)
        assert 5 in splits

    def test_different_characteristics(self, seq_file_path):
        for char in ['variation', 'agr_variation', 'sales_variation', 'var_over_sales']:
            splits = train_test_splits(seq_file_path, 'constant', char, [5], random_state=RS)
            X = splits[5][0]
            assert X.shape[0] > 0, f"No training samples for characteristic '{char}'"

    def test_reproducibility_with_same_seed(self, seq_file_path):
        """Same random_state should produce identical splits."""
        splits1 = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=123)
        splits2 = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=123)
        import numpy as np
        np.testing.assert_array_equal(splits1[5][0], splits2[5][0])


class TestTrainTestModels:
    """Tests for train_test_models()."""

    def test_runs_without_output(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        train_test_models(FAST_MODEL_DATA, splits)

    def test_saves_model_files(self, seq_file_path, tmp_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        output_path = str(tmp_path / 'results')
        os.makedirs(output_path)
        train_test_models(
            FAST_MODEL_DATA, splits,
            output_path=output_path,
            input_file_name=seq_file_path,
            leak_name='constant',
            char_name='variation',
        )
        exp_dir = os.path.join(output_path, 'experiment_1')
        assert os.path.isdir(exp_dir)
        assert os.path.exists(os.path.join(exp_dir, 'Naive Bayes_5_model.joblib'))
        assert os.path.exists(os.path.join(exp_dir, 'Naive Bayes_5_model_info.json'))
        assert os.path.exists(os.path.join(exp_dir, 'parameters.json'))

    def test_saved_model_loadable(self, seq_file_path, tmp_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        output_path = str(tmp_path / 'results')
        os.makedirs(output_path)
        train_test_models(
            FAST_MODEL_DATA, splits,
            output_path=output_path,
            input_file_name=seq_file_path,
            leak_name='constant',
            char_name='variation',
        )
        exp_dir = os.path.join(output_path, 'experiment_1')
        model, info = _load_model(exp_dir, win_size=5, model_name='Naive Bayes')
        from sklearn.pipeline import Pipeline
        assert isinstance(model, Pipeline)
        assert isinstance(model.named_steps['model'], GaussianNB)
        assert 'error_rates' in info
        assert 'error_MAE' in info['error_rates']
        assert 'error_MALE' in info['error_rates']

    def test_rejects_output_without_metadata(self, seq_file_path, tmp_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        output_path = str(tmp_path / 'results')
        os.makedirs(output_path)
        with pytest.raises(ValueError, match="output_path"):
            train_test_models(FAST_MODEL_DATA, splits, output_path=output_path)


class TestTrainingFunction:
    """Tests for the monolithic training() function."""

    def test_returns_dict_keyed_by_win_size(self, seq_file_path):
        result = training(
            seq_file_path, 'constant', 'variation',
            FAST_MODEL_DATA, win_sizes=[5], random_state=RS,
        )
        assert isinstance(result, dict)
        assert set(result.keys()) == {5}
        assert 'Naive Bayes' in result[5]
        assert 'error_MAE' in result[5]['Naive Bayes']

    def test_returns_all_requested_win_sizes(self, seq_file_path):
        result = training(
            seq_file_path, 'constant', 'variation',
            FAST_MODEL_DATA, win_sizes=[3, 5], random_state=RS,
        )
        assert set(result.keys()) == {3, 5}

    def test_with_output_path(self, seq_file_path, tmp_path):
        output_path = str(tmp_path / 'results')
        os.makedirs(output_path)
        training(
            seq_file_path, 'constant', 'variation',
            FAST_MODEL_DATA, output_path=output_path, win_sizes=[5], random_state=RS,
        )
        exp_dir = os.path.join(output_path, 'experiment_1')
        assert os.path.isdir(exp_dir)
