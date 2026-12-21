"""Tests for visualization functions."""

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing

import numpy as np
import pytest

from fuel_leak_detection_ml.visualization import (
    plot_confusion_matrices,
    plot_detection_timeline,
    plot_model_comparison,
    results_to_latex,
)


class TestPlotConfusionMatrices:
    def test_returns_figure(self):
        y_true = {'Model A': np.array([0, 0, 1, 1])}
        y_pred = {'Model A': np.array([0, 1, 1, 0])}
        fig = plot_confusion_matrices(y_true, y_pred)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_multiple_models(self):
        y_true = {
            'A': np.array([0, 0, 1, 1]),
            'B': np.array([0, 0, 1, 1]),
            'C': np.array([0, 0, 1, 1]),
        }
        y_pred = {
            'A': np.array([0, 0, 1, 1]),
            'B': np.array([1, 0, 1, 0]),
            'C': np.array([0, 1, 0, 1]),
        }
        fig = plot_confusion_matrices(y_true, y_pred)
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(visible) == 3
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_unnormalized(self):
        y_true = {'M': np.array([0, 0, 1, 1])}
        y_pred = {'M': np.array([0, 1, 1, 0])}
        fig = plot_confusion_matrices(y_true, y_pred, normalize=False)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotDetectionTimeline:
    def test_returns_figure_without_probs(self):
        y_test = [0, 0, 1, 1, 1]
        y_pred = np.array([0, 0, 1, 0, 1])
        fig = plot_detection_timeline(y_test, y_pred)
        assert fig is not None
        assert len(fig.axes) == 2  # ground truth + predictions
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_returns_figure_with_probs(self):
        y_test = [0, 0, 1, 1, 1]
        y_pred = np.array([0, 0, 1, 0, 1])
        y_probs = np.array([0.1, 0.2, 0.8, 0.4, 0.9])
        fig = plot_detection_timeline(y_test, y_pred, y_probs=y_probs)
        assert fig is not None
        assert len(fig.axes) == 3  # ground truth + predictions + probabilities
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotModelComparison:
    def test_returns_figure(self):
        results = {
            'NB': {'MAE': 0.15, 'MALE': 2.0},
            'LR': {'MAE': 0.10, 'MALE': 1.5},
            'RF': {'MAE': 0.08, 'MALE': 1.2},
        }
        fig = plot_model_comparison(results)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_subset_of_metrics(self):
        results = {
            'NB': {'MAE': 0.15, 'MALE': 2.0, 'AUC': 0.85},
            'LR': {'MAE': 0.10, 'MALE': 1.5, 'AUC': 0.90},
        }
        fig = plot_model_comparison(results, metrics=['MAE', 'AUC'])
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestResultsToLatex:
    def test_returns_string(self):
        import pandas as pd
        df = pd.DataFrame({'MAE': [0.1, 0.2], 'MALE': [1.0, 2.0]}, index=['NB', 'LR'])
        latex = results_to_latex(df, caption='Test', label='tab:test')
        assert isinstance(latex, str)
        assert 'tabular' in latex
        assert 'Test' in latex

    def test_contains_values(self):
        import pandas as pd
        df = pd.DataFrame({'MAE': [0.1234]}, index=['NB'])
        latex = results_to_latex(df)
        assert '0.1234' in latex
