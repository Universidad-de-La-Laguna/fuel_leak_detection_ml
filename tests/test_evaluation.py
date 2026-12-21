"""Tests for evaluation metrics and threshold computation."""

import numpy as np
import pytest

from fuel_leak_detection_ml.evaluation import (
    _compute_MAE_error,
    _compute_MALE_error,
    _cutoff_youdens_j,
    _cutoff_f1_score,
    compute_sequence_detection_rate,
)
from fuel_leak_detection_ml.persistence import NumpyEncoder


class TestComputeMAEError:
    def test_perfect_prediction(self):
        y_pred = np.array([1, 0, 1, 0])
        y_test = np.array([1, 0, 1, 0])
        assert _compute_MAE_error(y_pred, y_test) == 0.0

    def test_worst_prediction(self):
        y_pred = np.array([1, 1, 1, 1])
        y_test = np.array([0, 0, 0, 0])
        assert _compute_MAE_error(y_pred, y_test) == 1.0

    def test_partial_error(self):
        y_pred = np.array([1, 0, 0, 0])
        y_test = np.array([1, 1, 0, 0])
        # 1 error out of 4
        assert _compute_MAE_error(y_pred, y_test) == pytest.approx(0.25)

    def test_symmetric(self):
        y_pred = np.array([1, 0])
        y_test = np.array([0, 1])
        assert _compute_MAE_error(y_pred, y_test) == 1.0


class TestComputeMALEError:
    def test_perfect_prediction_zero_error(self):
        y_pred = [1, 1, 0, 0]
        y_test = [1, 1, 0, 0]
        y_leaks = [19.2, 19.2, 0, 0]
        penalty = 100
        assert _compute_MALE_error(y_pred, y_test, y_leaks, penalty) == 0.0

    def test_missed_leak_adds_leak_volume(self):
        """False negative: pred=0 when truth=1 should add the leak volume."""
        y_pred = [0, 0]
        y_test = [1, 1]
        y_leaks = [10.0, 20.0]
        penalty = 100
        result = _compute_MALE_error(y_pred, y_test, y_leaks, penalty)
        assert result == pytest.approx((10.0 + 20.0) / 2)

    def test_false_alarm_adds_penalty(self):
        """False positive: pred=1 when truth=0 should add the penalty."""
        y_pred = [1, 1]
        y_test = [0, 0]
        y_leaks = [0, 0]
        penalty = 50
        result = _compute_MALE_error(y_pred, y_test, y_leaks, penalty)
        assert result == pytest.approx((50 + 50) / 2)

    def test_mixed_errors(self):
        # 1 missed leak (volume 19.2), 1 false alarm (penalty 100), 2 correct
        y_pred = [0, 1, 1, 0]
        y_test = [1, 0, 1, 0]
        y_leaks = [19.2, 0, 19.2, 0]
        penalty = 100
        expected = (19.2 + 100) / 4
        assert _compute_MALE_error(y_pred, y_test, y_leaks, penalty) == pytest.approx(expected)

    def test_all_correct_no_leaks(self):
        y_pred = [0, 0, 0]
        y_test = [0, 0, 0]
        y_leaks = [0, 0, 0]
        penalty = 100
        assert _compute_MALE_error(y_pred, y_test, y_leaks, penalty) == 0.0


class TestCutoffYoudensJ:
    def test_returns_three_values(self):
        fpr = np.array([0.0, 0.1, 0.5, 1.0])
        tpr = np.array([0.0, 0.9, 0.95, 1.0])
        thresholds = np.array([1.0, 0.8, 0.3, 0.0])
        result = _cutoff_youdens_j(fpr, tpr, thresholds)
        assert len(result) == 3

    def test_selects_max_j(self):
        fpr = np.array([0.0, 0.1, 0.5, 1.0])
        tpr = np.array([0.0, 0.9, 0.95, 1.0])
        thresholds = np.array([1.0, 0.8, 0.3, 0.0])
        # J = tpr - fpr = [0, 0.8, 0.45, 0]
        # Max J is 0.8 at index 1 -> threshold=0.8, tpr=0.9, fpr=0.1
        thresh, tpr_val, fpr_val = _cutoff_youdens_j(fpr, tpr, thresholds)
        assert thresh == pytest.approx(0.8)
        assert tpr_val == pytest.approx(0.9)
        assert fpr_val == pytest.approx(0.1)

    def test_perfect_classifier(self):
        fpr = np.array([0.0, 0.0, 1.0])
        tpr = np.array([0.0, 1.0, 1.0])
        thresholds = np.array([1.0, 0.5, 0.0])
        thresh, tpr_val, fpr_val = _cutoff_youdens_j(fpr, tpr, thresholds)
        assert tpr_val == pytest.approx(1.0)
        assert fpr_val == pytest.approx(0.0)


class TestCutoffF1Score:
    def test_returns_three_values(self):
        precisions = np.array([1.0, 0.9, 0.5, 0.0])
        recalls = np.array([0.0, 0.5, 0.9, 1.0])
        thresholds = np.array([0.9, 0.5, 0.1])
        result = _cutoff_f1_score(precisions, recalls, thresholds)
        assert len(result) == 3

    def test_selects_max_f1(self):
        precisions = np.array([1.0, 0.8, 0.5])
        recalls = np.array([0.5, 0.8, 1.0])
        thresholds = np.array([0.9, 0.5])
        # F1 = 2*P*R/(P+R) = [2*1*0.5/1.5, 2*0.8*0.8/1.6, ...]
        # = [0.667, 0.8, ...] -> max at index 1 -> threshold=0.5
        thresh, p_val, r_val = _cutoff_f1_score(precisions, recalls, thresholds)
        assert thresh == pytest.approx(0.5)


class TestSequenceDetectionRate:
    """Tests for compute_sequence_detection_rate()."""

    def test_perfect_detection(self):
        # 2 leak sequences detected, 2 normal sequences clean
        tests_bin = [
            (np.array([[1]]), [1]),   # leak seq
            (np.array([[1]]), [1]),   # leak seq
            (np.array([[0]]), [0]),   # normal seq
            (np.array([[0]]), [0]),   # normal seq
        ]
        y_preds = [
            np.array([1]),  # correctly detected
            np.array([1]),  # correctly detected
            np.array([0]),  # correctly no alarm
            np.array([0]),  # correctly no alarm
        ]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['leak_detection_rate'] == 1.0
        assert result['false_alarm_rate'] == 0.0
        assert result['n_leak_sequences'] == 2
        assert result['n_normal_sequences'] == 2

    def test_missed_leak(self):
        tests_bin = [
            (np.array([[1]]), [1]),   # leak
            (np.array([[0]]), [0]),   # normal
        ]
        y_preds = [
            np.array([0]),  # MISSED
            np.array([0]),  # correct
        ]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['leak_detection_rate'] == 0.0
        assert result['false_alarm_rate'] == 0.0

    def test_false_alarm(self):
        tests_bin = [
            (np.array([[1]]), [1]),   # leak
            (np.array([[0]]), [0]),   # normal
        ]
        y_preds = [
            np.array([1]),  # correct
            np.array([1]),  # FALSE ALARM
        ]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['leak_detection_rate'] == 1.0
        assert result['false_alarm_rate'] == 1.0
        assert result['false_alarms'] == 1

    def test_multiwindow_any_detection_counts(self):
        """If any window in a leak sequence is predicted as leak, it counts as detected."""
        tests_bin = [
            (np.array([[1], [1], [1]]), [0, 0, 1]),  # leak starts at window 3
        ]
        y_preds = [
            np.array([0, 0, 1]),  # detected on last window
        ]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['leak_detection_rate'] == 1.0

    def test_multiwindow_all_must_be_clean(self):
        """For normal sequences, any single false alarm counts."""
        tests_bin = [
            (np.array([[0], [0], [0]]), [0, 0, 0]),  # all normal
        ]
        y_preds = [
            np.array([0, 1, 0]),  # one false alarm in the middle
        ]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['false_alarm_rate'] == 1.0

    def test_empty_inputs(self):
        result = compute_sequence_detection_rate([], [])
        assert result['leak_detection_rate'] == 0.0
        assert result['false_alarm_rate'] == 0.0
        assert result['n_leak_sequences'] == 0
        assert result['n_normal_sequences'] == 0


class TestNumpyEncoder:
    def test_encodes_array(self):
        import json
        arr = np.array([1, 2, 3])
        result = json.dumps(arr, cls=NumpyEncoder)
        assert result == '[1, 2, 3]'

    def test_encodes_2d_array(self):
        import json
        arr = np.array([[1, 2], [3, 4]])
        result = json.dumps(arr, cls=NumpyEncoder)
        assert json.loads(result) == [[1, 2], [3, 4]]

    def test_passes_through_normal_types(self):
        import json
        data = {'a': 1, 'b': 'hello', 'c': [1, 2]}
        result = json.dumps(data, cls=NumpyEncoder)
        assert json.loads(result) == data
