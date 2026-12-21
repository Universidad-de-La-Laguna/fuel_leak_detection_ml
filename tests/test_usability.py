"""Tests for Stage D API usability improvements."""

import os
import tempfile

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml.training import train_test_splits, train_test_models, _make_windows
from fuel_leak_detection_ml.persistence import load_experiment_results
from fuel_leak_detection_ml.features import register_characteristic, characteristics


FAST_MODELS = {'Naive Bayes': {'model': GaussianNB, 'grid': {}}}
RS = 42


class TestTrainTestModelsReturns:
    """D1: train_test_models should return results dict."""

    def test_returns_dict(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        result = train_test_models(FAST_MODELS, splits)
        assert isinstance(result, dict)

    def test_keyed_by_win_size(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        result = train_test_models(FAST_MODELS, splits)
        assert 5 in result

    def test_contains_model_results(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        result = train_test_models(FAST_MODELS, splits)
        nb = result[5]['Naive Bayes']
        assert 'best_score' in nb
        assert 'error_MAE' in nb
        assert 'error_MALE' in nb
        assert 'train_auc' in nb

    def test_best_score_is_float(self, seq_file_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        result = train_test_models(FAST_MODELS, splits)
        score = result[5]['Naive Bayes']['best_score']
        assert isinstance(score, float)
        assert 0.0 <= score <= 1.0


class TestLoadExperimentResults:
    """D2: load_experiment_results returns consolidated DataFrame."""

    def test_returns_dataframe(self, seq_file_path, tmp_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        out = str(tmp_path / 'results')
        os.makedirs(out)
        train_test_models(FAST_MODELS, splits, output_path=out,
                          input_file_name=seq_file_path, leak_name='constant', char_name='variation')
        df = load_experiment_results(os.path.join(out, 'experiment_1'))
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1

    def test_has_expected_columns(self, seq_file_path, tmp_path):
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=RS)
        out = str(tmp_path / 'results')
        os.makedirs(out)
        train_test_models(FAST_MODELS, splits, output_path=out,
                          input_file_name=seq_file_path, leak_name='constant', char_name='variation')
        df = load_experiment_results(os.path.join(out, 'experiment_1'))
        for col in ['model', 'win_size', 'best_score', 'mean_MAE', 'mean_MALE']:
            assert col in df.columns

    def test_empty_directory(self, tmp_path):
        os.makedirs(str(tmp_path / 'empty'))
        df = load_experiment_results(str(tmp_path / 'empty'))
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 0


class TestWindowSizeValidation:
    """D5: win_size < 1 should raise."""

    def test_zero_raises(self, sample_normal_sequence):
        with pytest.raises(ValueError, match="win_size must be >= 1"):
            _make_windows(sample_normal_sequence, win_size=0)

    def test_negative_raises(self, sample_normal_sequence):
        with pytest.raises(ValueError, match="win_size must be >= 1"):
            _make_windows(sample_normal_sequence, win_size=-1)


class TestRegisterCharacteristicOverwrite:
    """D4: overwrite flag in register_characteristic."""

    def test_overwrite_false_raises(self):
        with pytest.raises(ValueError, match="already registered"):
            register_characteristic('variation', lambda w: w['varia'])

    def test_overwrite_true_succeeds(self):
        original = characteristics['variation']
        try:
            register_characteristic('variation', lambda w: [0.0], overwrite=True)
            assert characteristics['variation'] is not original
        finally:
            characteristics['variation'] = original  # restore
