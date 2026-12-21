"""Tests for model persistence (dump/load) and result directory creation."""

import json
import os

import joblib
import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import GridSearchCV

from fuel_leak_detection_ml.persistence import (
    _dump_model,
    _load_model,
    _dump_parameters,
    _create_result_subdir,
)


@pytest.fixture
def trained_gs():
    """A minimal trained GridSearchCV object for testing persistence."""
    X = np.array([[1, 2], [3, 4], [5, 6], [7, 8], [9, 10],
                   [2, 3], [4, 5], [6, 7], [8, 9], [10, 11]])
    y = np.array([0, 1, 0, 1, 0, 1, 0, 1, 0, 1])
    gs = GridSearchCV(GaussianNB(), {}, cv=2, scoring='accuracy')
    gs.fit(X, y)
    return gs


class TestCreateResultSubdir:
    def test_creates_directory(self, tmp_path):
        result = _create_result_subdir(str(tmp_path))
        assert os.path.isdir(result)

    def test_increments_counter(self, tmp_path):
        path1 = _create_result_subdir(str(tmp_path))
        path2 = _create_result_subdir(str(tmp_path))
        assert path1 != path2
        assert path1.endswith('experiment_1')
        assert path2.endswith('experiment_2')

    def test_custom_prefix(self, tmp_path):
        result = _create_result_subdir(str(tmp_path), result_subdir='run_')
        assert 'run_1' in result


class TestDumpParameters:
    def test_creates_json_file(self, tmp_path):
        result_path = str(tmp_path)
        _dump_parameters(result_path, 'input.pkl', 'constant', 'variation',
                         {'win_sizes': [5, 10]})
        json_path = os.path.join(result_path, 'parameters.json')
        assert os.path.exists(json_path)

    def test_json_content(self, tmp_path):
        result_path = str(tmp_path)
        _dump_parameters(result_path, 'input.pkl', 'constant', 'variation',
                         {'win_sizes': [5, 10]})
        with open(os.path.join(result_path, 'parameters.json')) as f:
            data = json.load(f)
        assert data['input_file_name'] == 'input.pkl'
        assert data['leak_name'] == 'constant'
        assert data['char_name'] == 'variation'
        assert data['win_sizes'] == [5, 10]

    def test_does_not_mutate_caller_dict(self, tmp_path):
        param = {'win_sizes': [5, 10]}
        _dump_parameters(str(tmp_path), 'input.pkl', 'constant', 'variation', param)
        assert param == {'win_sizes': [5, 10]}


class TestDumpAndLoadModel:
    def test_dump_creates_files(self, tmp_path, trained_gs):
        result_path = str(tmp_path)
        _dump_model(result_path, trained_gs, win_size=5, model_name='Naive Bayes',
                    error_rates={'error_MAE': [0.1], 'error_MALE': [0.2]},
                    data={'tests_bin': [], 'y_tests_forecasts': []})

        assert os.path.exists(os.path.join(result_path, 'Naive Bayes_5_model.joblib'))
        assert os.path.exists(os.path.join(result_path, 'Naive Bayes_5_model_info.json'))

    def test_load_returns_model_and_info(self, tmp_path, trained_gs):
        result_path = str(tmp_path)
        _dump_model(result_path, trained_gs, win_size=5, model_name='Naive Bayes',
                    error_rates={'error_MAE': [0.1], 'error_MALE': [0.2]},
                    data={'tests_bin': [], 'y_tests_forecasts': []})

        model, info = _load_model(result_path, win_size=5, model_name='Naive Bayes')
        assert isinstance(model, GaussianNB)
        assert 'best_params' in info
        assert 'best_score' in info
        assert 'error_rates' in info

    def test_roundtrip_error_rates(self, tmp_path, trained_gs):
        result_path = str(tmp_path)
        error_rates = {'error_MAE': [0.15, 0.22], 'error_MALE': [1.5, 2.3]}
        _dump_model(result_path, trained_gs, win_size=5, model_name='Naive Bayes',
                    error_rates=error_rates,
                    data={'tests_bin': [], 'y_tests_forecasts': []})

        _, info = _load_model(result_path, win_size=5, model_name='Naive Bayes')
        assert info['error_rates']['error_MAE'] == pytest.approx(error_rates['error_MAE'])
        assert info['error_rates']['error_MALE'] == pytest.approx(error_rates['error_MALE'])

    def test_roundtrip_preserves_predictions(self, tmp_path, trained_gs):
        """Model loaded from disk should produce the same predictions."""
        result_path = str(tmp_path)
        _dump_model(result_path, trained_gs, win_size=5, model_name='Naive Bayes',
                    error_rates={'error_MAE': [], 'error_MALE': []},
                    data={'tests_bin': [], 'y_tests_forecasts': []})

        model, _ = _load_model(result_path, win_size=5, model_name='Naive Bayes')
        X_test = np.array([[1, 2], [9, 10]])
        original_pred = trained_gs.best_estimator_.predict(X_test)
        loaded_pred = model.predict(X_test)
        np.testing.assert_array_equal(original_pred, loaded_pred)

    def test_load_nonexistent_raises(self, tmp_path):
        with pytest.raises(Exception):
            _load_model(str(tmp_path), win_size=99, model_name='NoModel')
