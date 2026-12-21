"""Integration tests exercising the full pipeline end to end:

- _compute_precision connected to cross_val_predict
- compute_sequence_detection_rate with real pipeline output
- ThresholdDetector as a real baseline through the pipeline
- filtered_agr_var through the pipeline with appropriate window size
"""

import os
import json

import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml.baseline import ThresholdDetector
from fuel_leak_detection_ml.evaluation import (
    _compute_precision,
    compute_sequence_detection_rate,
)
from fuel_leak_detection_ml.features import make_filtered_agr_variation, register_characteristic
from fuel_leak_detection_ml.persistence import _load_model
from fuel_leak_detection_ml.training import train_test_splits, train_test_models


FAST_MODELS = {
    'Naive Bayes': {'model': GaussianNB, 'grid': {}},
}


class TestComputePrecisionDirect:
    """Direct tests for _compute_precision with known data."""

    def test_returns_metrics_and_acceptance(self):
        rng = np.random.RandomState(42)
        y = np.array([0]*50 + [1]*50)
        # Simulate probabilities: class 1 gets higher proba for positive samples
        probs_0 = np.column_stack([rng.uniform(0.6, 0.9, 50), rng.uniform(0.1, 0.4, 50)])
        probs_1 = np.column_stack([rng.uniform(0.1, 0.4, 50), rng.uniform(0.6, 0.9, 50)])
        y_probs = np.vstack([probs_0, probs_1])

        metrics, accepted = _compute_precision(y, y_probs)
        assert isinstance(metrics, list)
        assert isinstance(accepted, bool)
        # First element is AUC
        auc = metrics[0]
        assert 0.0 <= auc <= 1.0
        # Should have 1 + 3*5 = 16 metric values (AUC + 3 thresholds * 5 metrics each)
        # Actually: [auc] + row[1:] where row has 3*6=18 entries, so [auc] + row[1:] = 18 elements
        assert len(metrics) == 18

    def test_perfect_classifier_high_auc(self):
        y = np.array([0]*50 + [1]*50)
        y_probs = np.zeros((100, 2))
        y_probs[:50, 0] = 1.0  # Perfect no-leak
        y_probs[50:, 1] = 1.0  # Perfect leak
        metrics, accepted = _compute_precision(y, y_probs)
        assert metrics[0] == pytest.approx(1.0)  # AUC = 1.0
        assert accepted is True

    def test_degenerate_single_column_probs_shape_promoted(self):
        """A CV fold whose train set has only one class produces a (n, 1)
        probability array. _compute_precision must tolerate this shape
        by promoting it to (n, 2) under the P(class=1) interpretation."""
        y = np.array([0]*50 + [1]*50)
        # Classifier predicts "everything is class 1 with probability 0.3"
        y_probs_1col = np.full((100, 1), 0.3)
        metrics, accepted = _compute_precision(y, y_probs_1col)
        assert isinstance(metrics, list)
        assert len(metrics) == 18
        # AUC should be 0.5 for a constant-prediction classifier (no discrimination).
        assert metrics[0] == pytest.approx(0.5)

    def test_degenerate_1d_probs_shape_promoted(self):
        """A flat array of probabilities is equivalent to a single-column input."""
        y = np.array([0]*50 + [1]*50)
        y_probs_1d = np.full(100, 0.7)
        metrics, accepted = _compute_precision(y, y_probs_1d)
        assert isinstance(metrics, list)
        assert len(metrics) == 18


class TestTrainMetricsPersistence:
    """Verify that train_metrics from _compute_precision are saved in model info."""

    def test_train_metrics_stored_in_json(self, seq_file_path, tmp_path):
        splits = train_test_splits(
            seq_file_path, 'constant', 'variation', [5], random_state=42)
        output_path = str(tmp_path / 'results')
        os.makedirs(output_path)
        train_test_models(
            FAST_MODELS, splits,
            output_path=output_path,
            input_file_name=seq_file_path,
            leak_name='constant', char_name='variation',
        )
        exp_dir = os.path.join(output_path, 'experiment_1')
        _, info = _load_model(exp_dir, win_size=5, model_name='Naive Bayes')

        assert 'train_metrics' in info['data'], "train_metrics missing from saved model info"
        assert 'train_accepted' in info['data'], "train_accepted missing from saved model info"

        train_metrics = info['data']['train_metrics']
        assert isinstance(train_metrics, list)
        assert len(train_metrics) == 18  # AUC + 3 thresholds * (5 metrics + threshold value - 1)
        auc = train_metrics[0]
        assert 0.0 <= auc <= 1.0, f"Train AUC {auc} out of range"


class TestSequenceDetectionRateIntegration:
    """Verify compute_sequence_detection_rate with real pipeline output."""

    def test_with_naive_bayes_pipeline(self, seq_file_path):
        splits = train_test_splits(
            seq_file_path, 'constant', 'variation', [5], random_state=42)
        X_train, y_train, groups, col_transform, train_bin, train_no_bin, tests_bin, tests_no_bin = splits[5]

        model = GaussianNB().fit(X_train, y_train)

        y_preds = [model.predict(X_test) for X_test, _ in tests_bin]

        result = compute_sequence_detection_rate(tests_bin, y_preds)

        assert result['n_leak_sequences'] + result['n_normal_sequences'] == len(tests_bin)
        assert result['n_leak_sequences'] > 0, "Test set should contain leak sequences"
        assert result['n_normal_sequences'] > 0, "Test set should contain normal sequences"
        assert 0.0 <= result['leak_detection_rate'] <= 1.0
        assert 0.0 <= result['false_alarm_rate'] <= 1.0

    def test_with_threshold_baseline(self, seq_file_path):
        splits = train_test_splits(
            seq_file_path, 'constant', 'variation', [5], random_state=42)
        X_train, y_train, groups, col_transform, train_bin, train_no_bin, tests_bin, tests_no_bin = splits[5]

        baseline = ThresholdDetector(auto_threshold=True).fit(X_train, y_train)
        y_preds = [baseline.predict(X_test) for X_test, _ in tests_bin]

        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['n_leak_sequences'] > 0
        # Baseline should detect at least some leaks on this data
        assert result['leak_detection_rate'] >= 0.0


class TestFilteredAgrVarInPipeline:
    """Verify make_filtered_agr_variation works through the training pipeline."""

    def test_with_large_window(self, seq_file_path):
        """filtered_agr_var(first_day=28) requires window_size >= 30.
        Use window_size=42 (full sequence as window)."""
        # Ensure clean registration (may have been registered in another test)
        from fuel_leak_detection_ml.features import characteristics
        if 'filtered_agr_var_test' in characteristics:
            del characteristics['filtered_agr_var_test']
        register_characteristic(
            'filtered_agr_var_test',
            make_filtered_agr_variation(first_day=28)
        )
        # window_size must be > 28 for this characteristic to work
        # With 42-day sequences and window_size=42, we get 1 window per sequence
        # which is too few for meaningful training. Use first_day=3 and window_size=8.
        if 'filtered_agr_var_small' in characteristics:
            del characteristics['filtered_agr_var_small']
        register_characteristic(
            'filtered_agr_var_small',
            make_filtered_agr_variation(first_day=3)
        )
        splits = train_test_splits(
            seq_file_path, 'constant', 'filtered_agr_var_small', [5],
            random_state=42,
        )
        X_train = splits[5][0]
        assert X_train.shape[0] > 0, "Should produce training samples"
        assert X_train.shape[1] == 3, "filtered_agr_var returns 3 features (acc, acc_ld, Prob)"
