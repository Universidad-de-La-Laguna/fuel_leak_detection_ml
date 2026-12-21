"""Tests for the analytical functions: importance, delay, calibration, learning curves."""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml.evaluation import compute_detection_delay
from fuel_leak_detection_ml.visualization import (
    plot_feature_importance,
    plot_calibration_curve,
    plot_learning_curves,
)


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------

class TestPlotFeatureImportance:
    @pytest.fixture
    def trained_rf(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = RandomForestClassifier(n_estimators=10, random_state=42).fit(X, y)
        return model

    @pytest.fixture
    def trained_lr(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 3)
        y = (X[:, 0] > 0).astype(int)
        model = LogisticRegression(random_state=42).fit(X, y)
        return model

    def test_rf_returns_figure(self, trained_rf):
        fig = plot_feature_importance(trained_rf, model_name='RF')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_lr_returns_figure(self, trained_lr):
        fig = plot_feature_importance(trained_lr, model_name='LR')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_with_feature_names(self, trained_rf):
        fig = plot_feature_importance(
            trained_rf, feature_names=['A', 'B', 'C', 'D', 'E'], model_name='RF')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_unsupported_model_raises(self):
        model = GaussianNB().fit(np.array([[1], [2]]), np.array([0, 1]))
        with pytest.raises(ValueError, match="does not expose"):
            plot_feature_importance(model)


# ---------------------------------------------------------------------------
# Detection delay
# ---------------------------------------------------------------------------

class TestComputeDetectionDelay:
    def test_immediate_detection(self):
        tests_bin = [
            (np.array([[1]]), [0, 0, 1, 1, 1]),  # leak starts at index 2
        ]
        y_preds = [np.array([0, 0, 1, 1, 1])]  # detected immediately
        result = compute_detection_delay(tests_bin, y_preds)
        assert result['delays'] == [0]
        assert result['mean_delay'] == 0.0
        assert result['n_detected'] == 1
        assert result['n_missed'] == 0

    def test_delayed_detection(self):
        tests_bin = [
            (np.array([[1]]), [0, 0, 1, 1, 1]),
        ]
        y_preds = [np.array([0, 0, 0, 0, 1])]  # detected 2 windows late
        result = compute_detection_delay(tests_bin, y_preds)
        assert result['delays'] == [2]
        assert result['mean_delay'] == 2.0

    def test_missed_leak(self):
        tests_bin = [
            (np.array([[1]]), [0, 0, 1, 1, 1]),
        ]
        y_preds = [np.array([0, 0, 0, 0, 0])]  # never detected
        result = compute_detection_delay(tests_bin, y_preds)
        assert result['delays'] == []
        assert result['n_missed'] == 1
        assert np.isnan(result['mean_delay'])

    def test_normal_sequences_ignored(self):
        tests_bin = [
            (np.array([[1]]), [0, 0, 0]),  # normal sequence
        ]
        y_preds = [np.array([0, 0, 0])]
        result = compute_detection_delay(tests_bin, y_preds)
        assert result['n_detected'] == 0
        assert result['n_missed'] == 0

    def test_multiple_sequences(self):
        tests_bin = [
            (np.array([[1]]), [0, 1, 1]),  # leak at idx 1
            (np.array([[1]]), [0, 1, 1]),  # leak at idx 1
            (np.array([[1]]), [0, 0, 0]),  # normal
        ]
        y_preds = [
            np.array([0, 1, 1]),  # delay 0
            np.array([0, 0, 1]),  # delay 1
            np.array([0, 0, 0]),  # normal, ignored
        ]
        result = compute_detection_delay(tests_bin, y_preds)
        assert result['delays'] == [0, 1]
        assert result['mean_delay'] == pytest.approx(0.5)
        assert result['n_detected'] == 2


# ---------------------------------------------------------------------------
# Calibration curves
# ---------------------------------------------------------------------------

class TestPlotCalibrationCurve:
    def test_returns_figure(self):
        rng = np.random.RandomState(42)
        y_true = np.array([0] * 50 + [1] * 50)
        y_probs = rng.uniform(0, 1, 100)
        fig = plot_calibration_curve(y_true, y_probs, model_name='Test')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)


# ---------------------------------------------------------------------------
# Learning curves
# ---------------------------------------------------------------------------

class TestPlotLearningCurves:
    def test_returns_figure(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = (X[:, 0] > 0).astype(int)
        model = GaussianNB()
        fig = plot_learning_curves(model, X, y, cv=3)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)
