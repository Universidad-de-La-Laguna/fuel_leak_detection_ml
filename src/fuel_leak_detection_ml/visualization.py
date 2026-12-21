"""Visualization functions for leak detection model results."""

from __future__ import annotations

import glob
import json
import os

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator
from sklearn.metrics import confusion_matrix

from .types import ExperimentSpec


def _is_notebook() -> bool:
    """Detect if code is running inside a Jupyter/IPython notebook."""
    try:
        from IPython import get_ipython
        shell = get_ipython().__class__.__name__
        return shell == 'ZMQInteractiveShell'
    except Exception:
        return False


def _display_text(text: str) -> None:
    """Display formatted text, using rich rendering in notebooks or plain print otherwise."""
    if _is_notebook():
        from IPython.display import Markdown, display
        display(Markdown(text))
    else:
        print(text)


def _display_dataframe(df: pd.DataFrame) -> None:
    """Display a DataFrame, using rich rendering in notebooks or plain print otherwise."""
    if _is_notebook():
        from IPython.display import display
        display(df)
    else:
        print(df.to_string())


def _plot_precision_vs_recall(
    precisions: npt.NDArray[np.float64],
    recalls: npt.NDArray[np.float64],
    label: str | None = None,
    color: str = 'b',
    fig_num: int = 1,
    epsilon: float = 0.01,
    f1_p: float = 0,
    f1_r: float = 0,
) -> None:
    """Plot precision vs recall curve with acceptance region.

    :param precisions: Array of precision values
    :param recalls: Array of recall values
    :param label: Legend label
    :param color: Line color
    :param fig_num: Figure number
    :param epsilon: Axis margin
    :param f1_p: Precision at optimal F1 point (for marker)
    :param f1_r: Recall at optimal F1 point (for marker)
    """
    mpl.rc('axes', labelsize=14)
    mpl.rc('xtick', labelsize=12)
    mpl.rc('ytick', labelsize=12)
    plt.figure(fig_num)
    plt.fill([.95, 1 + epsilon, 1 + epsilon, .95], [.95, .95, 1 + epsilon, 1 + epsilon], '#99cc99')
    plt.plot(recalls, precisions, linewidth=2, label=label, color=color)
    plt.xlabel('Recall', fontsize=16)
    plt.ylabel('Precision', fontsize=16)
    plt.axis([0, 1 + epsilon, 0, 1 + epsilon])
    plt.grid(True)
    plt.plot([f1_r, f1_r], [0.0, f1_p], color=color, linestyle=':')
    plt.plot([0.0, f1_r], [f1_p, f1_p], color=color, linestyle=':')
    plt.plot([f1_r], [f1_p], color=color, marker='o')
    plt.legend()
    plt.title('Precision-Recall Curve', fontsize=16)


def _plot_roc_curve(
    fpr: npt.NDArray[np.float64],
    tpr: npt.NDArray[np.float64],
    label: str | None = None,
    color: str = 'b',
    fig_num: int = 1,
    epsilon: float = 0.01,
    tpr_y: float = 0,
    fpr_y: float = 0,
) -> None:
    """Plot ROC curve with acceptance region.

    :param fpr: Array of false positive rates
    :param tpr: Array of true positive rates
    :param label: Legend label
    :param color: Line color
    :param fig_num: Figure number
    :param epsilon: Axis margin
    :param tpr_y: TPR at optimal point (for marker)
    :param fpr_y: FPR at optimal point (for marker)
    """
    mpl.rc('axes', labelsize=14)
    mpl.rc('xtick', labelsize=12)
    mpl.rc('ytick', labelsize=12)
    plt.figure(fig_num)
    plt.fill([-epsilon, .05, .05, -epsilon], [.95, .95, 1 + epsilon, 1 + epsilon], '#99cc99')
    plt.plot(fpr, tpr, linewidth=2, label=label, color=color)
    plt.axis([-epsilon, 1, 0, 1 + epsilon])
    plt.xlabel('False Positive Rate (1-Specificity)', fontsize=16)
    plt.ylabel('True Positive Rate (Sensitivity)', fontsize=16)
    plt.grid(True)
    plt.plot([fpr_y, fpr_y], [0.0, tpr_y], color=color, linestyle=':')
    plt.plot([0.0, fpr_y], [tpr_y, tpr_y], color=color, linestyle=':')
    plt.plot([fpr_y], [tpr_y], color=color, marker='o')
    plt.legend()
    plt.title('ROC Curve', fontsize=16)


def plot_confusion_matrices(
    y_true_per_model: dict[str, npt.NDArray[np.int64]],
    y_pred_per_model: dict[str, npt.NDArray[np.int64]],
    normalize: bool = True,
    figsize_per_model: tuple[float, float] = (4, 3.5),
) -> plt.Figure:
    """Plot a grid of confusion matrix heatmaps, one per model.

    :param y_true_per_model: Dict mapping model name to ground truth labels.
    :param y_pred_per_model: Dict mapping model name to predicted labels.
    :param normalize: If True, normalize by row (true label). Default True.
    :param figsize_per_model: Width and height per subplot in inches.
    :return: The matplotlib Figure object.
    """
    model_names = list(y_true_per_model.keys())
    n = len(model_names)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(figsize_per_model[0] * ncols, figsize_per_model[1] * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = axes.flatten()

    for i, name in enumerate(model_names):
        cm = confusion_matrix(y_true_per_model[name], y_pred_per_model[name])
        if normalize and cm.sum() > 0:
            cm_display = cm.astype(float) / cm.sum(axis=1, keepdims=True)
            fmt = '.2f'
        else:
            cm_display = cm
            fmt = 'd'
        sns.heatmap(cm_display, annot=True, fmt=fmt, cmap='Blues',
                    xticklabels=['No Leak', 'Leak'],
                    yticklabels=['No Leak', 'Leak'],
                    ax=axes[i], cbar=False)
        axes[i].set_title(name, fontsize=12)
        axes[i].set_ylabel('True Label', fontsize=10)
        axes[i].set_xlabel('Predicted Label', fontsize=10)

    for j in range(i + 1, len(axes)):
        axes[j].set_visible(False)

    fig.tight_layout()
    return fig


def plot_feature_importance(
    model: BaseEstimator,
    feature_names: list[str] | None = None,
    model_name: str = 'Model',
    top_n: int = 20,
) -> plt.Figure:
    """Plot feature importances for a trained model.

    Supports models with ``feature_importances_`` (RF, DT) or ``coef_`` (LR).
    Falls back to absolute coefficient values for linear models.

    :param model: Trained sklearn model.
    :param feature_names: Optional feature names.
    :param model_name: Name for the plot title.
    :param top_n: Maximum number of features to display.
    :return: matplotlib Figure.
    :raises ValueError: If the model exposes neither ``feature_importances_``
        nor ``coef_``.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_).flatten()
    else:
        raise ValueError(f"Model {type(model).__name__} does not expose feature importances or coefficients")

    n_feat = len(importances)
    if feature_names is None:
        feature_names = [f'Feature {i}' for i in range(n_feat)]

    indices = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(indices))))
    ax.barh(range(len(indices)), importances[indices], color='steelblue')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.invert_yaxis()
    ax.set_xlabel('Importance')
    ax.set_title(f'Feature Importance: {model_name}')
    ax.grid(True, alpha=0.3, axis='x')
    fig.tight_layout()
    return fig


def plot_calibration_curve(
    y_true: npt.NDArray[np.int64],
    y_probs: npt.NDArray[np.float64],
    model_name: str = 'Model',
    n_bins: int = 10,
) -> plt.Figure:
    """Plot reliability diagram (calibration curve).

    Shows whether predicted probabilities match observed frequencies.

    :param y_true: Binary ground truth labels.
    :param y_probs: Predicted probabilities for the positive class.
    :param model_name: Name for the legend.
    :param n_bins: Number of bins for calibration curve.
    :return: matplotlib Figure.
    """
    from sklearn.calibration import calibration_curve

    fraction_pos, mean_predicted = calibration_curve(y_true, y_probs, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(7, 6))
    ax.plot([0, 1], [0, 1], 'k--', label='Perfectly calibrated')
    ax.plot(mean_predicted, fraction_pos, 's-', label=model_name, color='steelblue')
    ax.set_xlabel('Mean predicted probability')
    ax.set_ylabel('Fraction of positives')
    ax.set_title('Calibration Curve (Reliability Diagram)')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_learning_curves(
    model: BaseEstimator,
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int64],
    cv: int = 5,
    scoring: str = 'roc_auc',
    train_sizes: npt.NDArray[np.float64] | None = None,
) -> plt.Figure:
    """Plot learning curves (train/validation score vs training set size).

    Diagnoses underfitting (both scores low) vs overfitting (large gap).

    :param model: Unfitted sklearn estimator.
    :param X: Feature matrix.
    :param y: Labels.
    :param cv: Number of cross-validation folds.
    :param scoring: Scoring metric.
    :param train_sizes: Array of training set size fractions.
    :return: matplotlib Figure.
    """
    from sklearn.model_selection import learning_curve

    if train_sizes is None:
        train_sizes = np.linspace(0.1, 1.0, 8)

    train_sizes_abs, train_scores, val_scores = learning_curve(
        model, X, y, cv=cv, scoring=scoring,
        train_sizes=train_sizes, n_jobs=-1,
    )

    train_mean = np.mean(train_scores, axis=1)
    train_std = np.std(train_scores, axis=1)
    val_mean = np.mean(val_scores, axis=1)
    val_std = np.std(val_scores, axis=1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.fill_between(train_sizes_abs, train_mean - train_std, train_mean + train_std, alpha=0.15, color='steelblue')
    ax.fill_between(train_sizes_abs, val_mean - val_std, val_mean + val_std, alpha=0.15, color='tomato')
    ax.plot(train_sizes_abs, train_mean, 'o-', color='steelblue', label='Training score')
    ax.plot(train_sizes_abs, val_mean, 'o-', color='tomato', label='Validation score')
    ax.set_xlabel('Training set size')
    ax.set_ylabel(scoring)
    ax.set_title('Learning Curves')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


def plot_detection_timeline(
    y_test: list[int],
    y_pred: npt.NDArray[np.int64],
    y_probs: npt.NDArray[np.float64] | None = None,
    model_name: str = 'Model',
) -> plt.Figure:
    """Plot a single test sequence showing per-window predictions.

    Displays the ground truth leak labels, the model predictions
    (colored by correct/incorrect), and optionally the probability values.

    :param y_test: Ground truth binary labels for each window.
    :param y_pred: Predicted binary labels for each window.
    :param y_probs: Optional predicted probabilities (positive class).
    :param model_name: Name for the plot title.
    :return: matplotlib Figure.
    """
    y_test = np.asarray(y_test)
    y_pred = np.asarray(y_pred)
    n = len(y_test)
    days = np.arange(n)

    n_panels = 3 if y_probs is not None else 2
    fig, axes = plt.subplots(n_panels, 1, figsize=(12, 2.5 * n_panels), sharex=True)

    # Panel 1: Ground truth
    axes[0].bar(days, y_test, color='steelblue', alpha=0.7)
    axes[0].set_ylabel('Ground Truth')
    axes[0].set_yticks([0, 1])
    axes[0].set_yticklabels(['No Leak', 'Leak'])
    axes[0].grid(True, alpha=0.3)

    # Panel 2: Predictions (colored by correctness)
    correct = y_pred == y_test
    colors = ['green' if c else 'red' for c in correct]
    axes[1].bar(days, y_pred, color=colors, alpha=0.7)
    axes[1].set_ylabel('Prediction')
    axes[1].set_yticks([0, 1])
    axes[1].set_yticklabels(['No Leak', 'Leak'])
    axes[1].grid(True, alpha=0.3)

    # Panel 3: Probabilities
    if y_probs is not None:
        y_probs = np.asarray(y_probs)
        axes[2].bar(days, y_probs, color='darkorange', alpha=0.7)
        axes[2].axhline(y=0.5, color='black', linewidth=0.8, linestyle='--')
        axes[2].set_ylabel('P(Leak)')
        axes[2].set_ylim(0, 1)
        axes[2].grid(True, alpha=0.3)

    axes[-1].set_xlabel('Window index')
    fig.suptitle(f'Detection Timeline: {model_name}', fontsize=13)
    fig.tight_layout()
    return fig


def plot_model_comparison(
    results: dict[str, dict[str, float]],
    metrics: list[str] | None = None,
) -> plt.Figure:
    """Multi-panel bar chart comparing models across metrics.

    :param results: Dict mapping model names to metric dicts.
        Example: ``{'NB': {'MAE': 0.1, 'MALE': 1.5}, 'LR': {'MAE': 0.08, ...}}``.
    :param metrics: List of metric names to plot. If None, plots all.
    :return: matplotlib Figure.
    """
    df = pd.DataFrame(results).T
    if metrics is not None:
        df = df[metrics]

    n_metrics = len(df.columns)
    fig, axes = plt.subplots(1, n_metrics, figsize=(5 * n_metrics, 5))
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, df.columns):
        values = df[metric].values
        model_names = df.index.tolist()
        bars = ax.barh(model_names, values, color='steelblue', alpha=0.8)
        ax.set_xlabel(metric)
        ax.set_title(metric, fontsize=12)
        ax.grid(True, alpha=0.3, axis='x')
        # Add value labels
        for bar, val in zip(bars, values):
            ax.text(bar.get_width() + 0.005 * max(values), bar.get_y() + bar.get_height() / 2,
                    f'{val:.4f}', va='center', fontsize=9)

    fig.suptitle('Model Comparison', fontsize=14)
    fig.tight_layout()
    return fig


def results_to_latex(
    df: pd.DataFrame,
    caption: str = 'Results',
    label: str = 'tab:results',
) -> str:
    """Export a results DataFrame to a LaTeX table string.

    Uses booktabs formatting suitable for scientific publications.

    :param df: DataFrame to export.
    :param caption: LaTeX table caption.
    :param label: LaTeX label for cross-referencing.
    :return: LaTeX table string.
    """
    latex = df.to_latex(
        float_format='%.4f',
        caption=caption,
        label=label,
        bold_rows=True,
    )
    return latex


def plot_error_by_leak_day(
    project_root_dir: str,
    result_subdir: str,
    win_size: int,
    experiment_list: list[ExperimentSpec],
) -> None:
    """Plot per-day error rate after leak onset for each model.

    Reads saved experiment results and shows how detection accuracy evolves
    as the leak progresses (day 1 to day ``win_size``). This answers the
    question: "From which day does the model reliably detect the leak?"

    :param project_root_dir: Path to the project directory
    :param result_subdir: Subdirectory prefix for experiment results
    :param win_size: Window size of the models to visualize
    :param experiment_list: List of experiment dicts with keys: feature, leak, exp_numbers
    """
    for experiment in experiment_list:
        feature, leak, exp_numbers = experiment['feature'], experiment['leak'], experiment['exp_numbers']
        result_data: list[dict] = []

        for exp_number in exp_numbers:
            dirname = os.path.join(project_root_dir, result_subdir + exp_number)
            for resultfile in glob.glob(dirname + '/*_' + str(win_size) + '_model_info.json'):
                modelname = os.path.basename(resultfile).split('_')[0]
                with open(resultfile, 'r') as f:
                    result_info = json.load(f)
                    y_tests = [test_bin[1] for test_bin in result_info['data']['tests_bin']]
                    y_pred = [y_test_forecast['y_test_pred'] for y_test_forecast in result_info['data']['y_tests_forecasts']]
                    error_rates = np.mean(abs(np.array(y_tests) - np.array(y_pred)), axis=0)
                    result_data = result_data + [{'modelname': modelname,
                                                  'day': day + 1,
                                                  'error_rate': error_rates[day]} for day in range(win_size)]
                    _display_text(f"**{modelname}**, **best params** = {result_info['best_params']}")

        result_df = pd.DataFrame(result_data)
        _display_text(f'**Feature: {feature}, Leak Type:{leak}**')

        for plot_value in ['error_rate']:
            value_df = result_df.pivot(index='day', columns='modelname', values=plot_value).sort_index()
            _display_dataframe(value_df)
            ax = value_df.plot.line(title=plot_value)
            plt.title('')
            plt.ylabel('Error rate', fontsize=12)
            plt.xlabel('Days with leak', fontsize=12)
            y_min, y_max = ax.get_ylim()
            ax.set_ylim(0, y_max)
            ax.set_yticks(np.arange(0, y_max, 0.05))
            plt.grid()
            plt.show()
            plt.close()
