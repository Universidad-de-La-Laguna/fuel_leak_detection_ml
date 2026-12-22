"""Tests for the ThresholdDetector baseline classifier."""

import numpy as np
import pytest
from sklearn.utils.estimator_checks import parametrize_with_checks

from fuel_leak_detection_ml.baseline import ThresholdDetector


class TestThresholdDetector:
    """Unit tests for ThresholdDetector."""

    @pytest.fixture
    def simple_data(self):
        """Linearly separable data: leak windows have negative feature sums."""
        rng = np.random.RandomState(42)
        X_normal = rng.normal(1.0, 0.5, (50, 3))   # positive sum -> no leak
        X_leak = rng.normal(-1.0, 0.5, (50, 3))     # negative sum -> leak
        X = np.vstack([X_normal, X_leak])
        y = np.array([0] * 50 + [1] * 50)
        return X, y

    def test_fit_returns_self(self, simple_data):
        X, y = simple_data
        det = ThresholdDetector()
        result = det.fit(X, y)
        assert result is det

    def test_predict_shape(self, simple_data):
        X, y = simple_data
        det = ThresholdDetector().fit(X, y)
        preds = det.predict(X)
        assert preds.shape == (len(X),)

    def test_predict_binary(self, simple_data):
        X, y = simple_data
        det = ThresholdDetector().fit(X, y)
        preds = det.predict(X)
        assert set(np.unique(preds)).issubset({0, 1})

    def test_predict_proba_shape(self, simple_data):
        X, y = simple_data
        det = ThresholdDetector().fit(X, y)
        proba = det.predict_proba(X)
        assert proba.shape == (len(X), 2)

    def test_predict_proba_sums_to_one(self, simple_data):
        X, y = simple_data
        det = ThresholdDetector().fit(X, y)
        proba = det.predict_proba(X)
        np.testing.assert_allclose(proba.sum(axis=1), 1.0, atol=1e-10)

    def test_predict_proba_matches_explicit_sigmoid(self, simple_data):
        """expit form must equal 1/(1+exp(s-t)) up to floating-point rounding."""
        X, y = simple_data
        det = ThresholdDetector().fit(X, y)
        proba = det.predict_proba(X)
        scores = X.sum(axis=1)
        expected = 1.0 / (1.0 + np.exp(scores - det.threshold_))
        np.testing.assert_allclose(proba[:, 1], expected, rtol=1e-12, atol=0)
        np.testing.assert_allclose(proba[:, 0], 1.0 - expected, rtol=1e-12, atol=0)

    def test_predict_proba_no_overflow_for_extreme_scores(self):
        """Extreme scores must not raise overflow RuntimeWarning and saturate to 0/1."""
        det = ThresholdDetector(threshold=0.0, auto_threshold=False)
        det.fit(np.array([[0.0], [1.0]]), np.array([0, 1]))
        X = np.array([[1e4], [-1e4]])
        with np.errstate(over='raise'):
            proba = det.predict_proba(X)
        assert proba[0, 1] == 0.0  # very positive score -> P(leak) = 0
        assert proba[1, 1] == 1.0  # very negative score -> P(leak) = 1

    def test_auto_threshold_achieves_reasonable_accuracy(self, simple_data):
        """On well-separated data, auto threshold should achieve >80% accuracy."""
        X, y = simple_data
        det = ThresholdDetector(auto_threshold=True).fit(X, y)
        preds = det.predict(X)
        accuracy = np.mean(preds == y)
        assert accuracy > 0.8, f"Accuracy {accuracy} too low on separable data"

    def test_fixed_threshold(self):
        """With auto_threshold=False, the provided threshold is used."""
        X = np.array([[1.0], [-1.0], [0.5], [-0.5]])
        y = np.array([0, 1, 0, 1])
        det = ThresholdDetector(threshold=0.0, auto_threshold=False).fit(X, y)
        preds = det.predict(X)
        # sum < 0 -> leak: [-1.0] and [-0.5] are leak
        assert list(preds) == [0, 1, 0, 1]

    def test_classes_attribute(self, simple_data):
        X, y = simple_data
        det = ThresholdDetector().fit(X, y)
        np.testing.assert_array_equal(det.classes_, [0, 1])

    def test_works_in_pipeline(self, seq_file_path):
        """Integration: ThresholdDetector works through the full training pipeline."""
        from fuel_leak_detection_ml.training import train_test_splits, train_test_models

        baseline_models = {
            'Threshold': {'model': ThresholdDetector, 'grid': {}},
        }
        splits = train_test_splits(
            seq_file_path, 'constant', 'variation', [5], random_state=42,
        )
        # Should not raise
        train_test_models(baseline_models, splits)
