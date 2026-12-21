"""Non-ML baseline detector for benchmarking.

Provides a simple threshold-based leak detector that follows the sklearn
estimator API, so it can be used in the same training pipeline as the
ML models. This allows quantifying the added value of ML over a rule-based
approach.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin


class ThresholdDetector(ClassifierMixin, BaseEstimator):
    """Threshold-based leak detector baseline.

    Classifies a feature window as 'leak' if the sum of its features
    falls below a negative threshold, indicating cumulative fuel loss.

    When ``auto_threshold=True`` (default), the threshold is learned from
    the training data by finding the value that maximizes the F1 score.
    Otherwise, the fixed ``threshold`` value is used.

    When used inside ``GridSearchCV`` (the default training pipeline), the
    threshold is optimised independently in each cross-validation fold,
    preventing overfitting to the full training set. The reported best score
    reflects out-of-fold performance, not re-substitution.

    This classifier follows the sklearn estimator API and can be included
    in ``model_data`` for direct comparison with ML models.

    :param threshold: Fixed decision threshold. A window is classified as
        'leak' if ``sum(features) < threshold``. Default: 0.0.
    :param auto_threshold: If True, learn the optimal threshold from
        training data during ``fit()``. Default: True.

    Example::

        from fuel_leak_detection_ml.baseline import ThresholdDetector

        baseline_models = {
            'Threshold (auto)': {
                'model': ThresholdDetector,
                'grid': {},
            },
        }
        # Use alongside ML models in training()
    """

    def __init__(self, threshold: float = 0.0, auto_threshold: bool = True):
        self.threshold = threshold
        self.auto_threshold = auto_threshold

    def fit(
        self,
        X: npt.NDArray[np.float64],
        y: npt.NDArray[np.int64],
    ) -> ThresholdDetector:
        """Fit the detector, optionally learning the optimal threshold.

        :param X: Training feature matrix (n_samples, n_features).
        :param y: Binary labels (0 = no leak, 1 = leak).
        :return: self
        """
        self.classes_ = np.array([0, 1])
        # y may arrive as a Python list (e.g. through the training pipeline);
        # without conversion `y == 1` is a scalar False and every candidate
        # threshold scores F1 = 0, silently degrading to the 5th percentile.
        y = np.asarray(y)

        if self.auto_threshold:
            scores = X.sum(axis=1)
            best_f1 = -1.0
            best_t = 0.0
            # Search over candidate thresholds (percentiles of the score distribution)
            candidates = np.percentile(scores, np.arange(5, 100, 5))
            for t in candidates:
                preds = (scores < t).astype(int)
                tp = np.sum((preds == 1) & (y == 1))
                fp = np.sum((preds == 1) & (y == 0))
                fn = np.sum((preds == 0) & (y == 1))
                precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                if f1 > best_f1:
                    best_f1 = f1
                    best_t = t
            self.threshold_ = best_t
        else:
            self.threshold_ = self.threshold

        return self

    def predict(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.int64]:
        """Predict leak/no-leak for each window.

        :param X: Feature matrix (n_samples, n_features).
        :return: Binary predictions (0 or 1).
        """
        scores = X.sum(axis=1)
        return (scores < self.threshold_).astype(int)

    def predict_proba(self, X: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Predict class probabilities using a sigmoid transformation.

        :param X: Feature matrix (n_samples, n_features).
        :return: Array of shape (n_samples, 2) with [P(no-leak), P(leak)].
        """
        scores = X.sum(axis=1)
        # Sigmoid centered on threshold: more negative score = higher leak
        # probability. expit(t - s) == 1 / (1 + exp(s - t)) exactly, but is
        # numerically stable: no overflow RuntimeWarning for extreme scores.
        leak_proba = expit(self.threshold_ - scores)
        return np.column_stack([1.0 - leak_proba, leak_proba])
