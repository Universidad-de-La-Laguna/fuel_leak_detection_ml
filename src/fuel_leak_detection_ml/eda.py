"""Exploratory Data Analysis tools for fuel leak detection.

Provides functions for inspecting raw tank data, sequence distributions,
feature space separability, and class balance before training models.
"""

from __future__ import annotations

from typing import Iterable

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

from .types import SequenceFile, TankData

# ---------------------------------------------------------------------------
# 1. Raw data exploration
# ---------------------------------------------------------------------------

def summary_statistics(tanks: Iterable[TankData]) -> pd.DataFrame:
    """Compute per-tank descriptive statistics.

    :param tanks: Iterable of tank dictionaries.
    :return: DataFrame with one row per tank and columns for each variable's
        mean, std, min, max, count, and nan_count.
    """
    rows = []
    for i, tank in enumerate(tanks):
        row: dict = {'tank_id': i}
        for key in ['start', 'final', 'sales', 'theor', 'varia']:
            vals = np.array(tank[key], dtype=float)
            row[f'{key}_count'] = len(vals)
            row[f'{key}_nan'] = int(np.isnan(vals).sum())
            clean = vals[~np.isnan(vals)]
            if len(clean) > 0:
                row[f'{key}_mean'] = float(np.mean(clean))
                row[f'{key}_std'] = float(np.std(clean))
                row[f'{key}_min'] = float(np.min(clean))
                row[f'{key}_max'] = float(np.max(clean))
            else:
                row[f'{key}_mean'] = float('nan')
                row[f'{key}_std'] = float('nan')
                row[f'{key}_min'] = float('nan')
                row[f'{key}_max'] = float('nan')
        rows.append(row)
    return pd.DataFrame(rows).set_index('tank_id')


def detect_data_quality_issues(tanks: Iterable[TankData]) -> pd.DataFrame:
    """Detect common data quality issues in tank inventory data.

    Flags: NaN values, negative sales, stock increases without refill,
    extreme variation outliers, and insufficient data length.

    :param tanks: Iterable of tank dictionaries.
    :return: DataFrame with one row per detected issue.
    """
    issues = []
    for i, tank in enumerate(tanks):
        vals = {k: np.array(tank[k], dtype=float) for k in ['start', 'final', 'sales', 'theor', 'varia']}

        # NaN check
        for key, arr in vals.items():
            nan_count = int(np.isnan(arr).sum())
            if nan_count > 0:
                issues.append({'tank_id': i, 'issue': 'nan_values',
                               'detail': f'{nan_count} NaN in {key}'})

        # Negative sales
        neg_sales = int(np.sum(vals['sales'] < 0))
        if neg_sales > 0:
            issues.append({'tank_id': i, 'issue': 'negative_sales',
                           'detail': f'{neg_sales} days with negative sales'})

        # Stock increase without refill (start[t] > final[t-1] + threshold)
        if len(vals['start']) > 1:
            diffs = vals['start'][1:] - vals['final'][:-1]
            refill_threshold = 500.0  # litres
            suspicious = int(np.sum(diffs > refill_threshold))
            if suspicious > 0:
                issues.append({'tank_id': i, 'issue': 'possible_refills',
                               'detail': f'{suspicious} detected refill events (>{refill_threshold}L increase)'})

        # Extreme variation outliers (|varia| > 3*std)
        varia = vals['varia']
        varia_clean = varia[~np.isnan(varia)]
        if len(varia_clean) > 1:
            mean_v, std_v = np.mean(varia_clean), np.std(varia_clean)
            if std_v > 0:
                outliers = int(np.sum(np.abs(varia_clean - mean_v) > 3 * std_v))
                if outliers > 0:
                    issues.append({'tank_id': i, 'issue': 'variation_outliers',
                                   'detail': f'{outliers} days with |variation| > 3*std'})

        # Insufficient length
        if len(vals['start']) < 42:
            issues.append({'tank_id': i, 'issue': 'insufficient_data',
                           'detail': f'{len(vals["start"])} days (need >= 42 for sequences)'})

    return pd.DataFrame(issues) if issues else pd.DataFrame(columns=['tank_id', 'issue', 'detail'])


def plot_tank_timeseries(
    tank_data: TankData,
    tank_name: str | None = None,
) -> plt.Figure:
    """Plot daily time series for a single tank.

    Shows stock levels, sales, and variation as subplots.

    :param tank_data: Tank dictionary with keys start, final, sales, theor, varia.
    :param tank_name: Optional title for the plot.
    :return: The matplotlib Figure object.
    """
    days = np.arange(len(tank_data['start']))
    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)

    # Stock levels
    axes[0].plot(days, tank_data['start'], label='Start stock', alpha=0.8)
    axes[0].plot(days, tank_data['final'], label='Final stock', alpha=0.8)
    axes[0].plot(days, tank_data['theor'], label='Theoretical', linestyle='--', alpha=0.6)
    axes[0].set_ylabel('Stock (litres)')
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # Sales
    axes[1].bar(days, tank_data['sales'], color='steelblue', alpha=0.7)
    axes[1].set_ylabel('Sales (litres)')
    axes[1].grid(True, alpha=0.3)

    # Variation
    colors = ['red' if v < 0 else 'green' for v in tank_data['varia']]
    axes[2].bar(days, tank_data['varia'], color=colors, alpha=0.7)
    axes[2].axhline(y=0, color='black', linewidth=0.5)
    axes[2].set_ylabel('Variation (litres)')
    axes[2].set_xlabel('Day')
    axes[2].grid(True, alpha=0.3)

    title = f'Tank: {tank_name}' if tank_name else 'Tank Time Series'
    fig.suptitle(title, fontsize=14)
    fig.tight_layout()
    return fig


def sequence_balance_report(
    seq_data: SequenceFile,
    win_sizes: list[int],
) -> pd.DataFrame:
    """Report class balance for each window size.

    :param seq_data: Loaded sequence file.
    :param win_sizes: List of window sizes to analyze.
    :return: DataFrame with columns: win_size, total_windows, leak_windows,
        no_leak_windows, leak_ratio.
    """
    from .training import _make_windows

    rows = []
    all_seqs = seq_data['normal'] + seq_data.get('constant', []) + seq_data.get('variable', [])
    for ws in win_sizes:
        n_leak = 0
        n_noleak = 0
        for seq in all_seqs:
            _, leaks = _make_windows(seq, ws, binary=True)
            n_leak += sum(1 for lbl in leaks if lbl == 1)
            n_noleak += sum(1 for lbl in leaks if lbl == 0)
        total = n_leak + n_noleak
        rows.append({
            'win_size': ws,
            'total_windows': total,
            'leak_windows': n_leak,
            'no_leak_windows': n_noleak,
            'leak_ratio': n_leak / total if total > 0 else 0.0,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. Feature space and class separability
# ---------------------------------------------------------------------------

def compute_separability_metrics(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int64] | list[int],
) -> pd.DataFrame:
    """Compute per-feature class separability measures.

    Calculates Fisher's discriminant ratio, KS statistic, and univariate
    ROC-AUC for each feature dimension.

    :param X: Feature matrix (n_samples, n_features).
    :param y: Binary class labels (0 or 1).
    :return: DataFrame with one row per feature and columns: feature_index,
        fisher_ratio, ks_statistic, ks_pvalue, univariate_auc.
    """
    from scipy.stats import ks_2samp

    y = np.asarray(y)
    X0 = X[y == 0]
    X1 = X[y == 1]
    rows = []
    for j in range(X.shape[1]):
        feat_0 = X0[:, j]
        feat_1 = X1[:, j]

        # Fisher's discriminant ratio
        mu0, mu1 = np.mean(feat_0), np.mean(feat_1)
        var0, var1 = np.var(feat_0), np.var(feat_1)
        fisher = (mu1 - mu0) ** 2 / (var0 + var1) if (var0 + var1) > 0 else 0.0

        # KS test
        ks_stat, ks_p = ks_2samp(feat_0, feat_1)

        # Univariate AUC
        try:
            auc = roc_auc_score(y, X[:, j])
            auc = max(auc, 1 - auc)  # ensure AUC >= 0.5
        except ValueError:
            auc = 0.5

        rows.append({
            'feature_index': j,
            'fisher_ratio': float(fisher),
            'ks_statistic': float(ks_stat),
            'ks_pvalue': float(ks_p),
            'univariate_auc': float(auc),
        })
    return pd.DataFrame(rows)


def plot_feature_distributions(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int64] | list[int],
    feature_names: list[str] | None = None,
    max_features: int = 12,
) -> plt.Figure:
    """Plot overlapping histograms of each feature for class 0 vs class 1.

    :param X: Feature matrix.
    :param y: Binary class labels.
    :param feature_names: Optional feature names for x-axis labels.
    :param max_features: Maximum number of features to plot.
    :return: matplotlib Figure.
    """
    y = np.asarray(y)
    n_feat = min(X.shape[1], max_features)
    ncols = min(n_feat, 4)
    nrows = (n_feat + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols, 3 * nrows))
    if n_feat == 1:
        axes = np.array([axes])
    axes = np.atleast_1d(axes).flatten()

    for j in range(n_feat):
        ax = axes[j]
        ax.hist(X[y == 0, j], bins=30, alpha=0.6, label='No Leak', color='steelblue', density=True)
        ax.hist(X[y == 1, j], bins=30, alpha=0.6, label='Leak', color='tomato', density=True)
        name = feature_names[j] if feature_names and j < len(feature_names) else f'Feature {j}'
        ax.set_title(name, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for j in range(n_feat, len(axes)):
        axes[j].set_visible(False)

    fig.suptitle('Feature Distributions by Class', fontsize=13)
    fig.tight_layout()
    return fig


def plot_feature_scatter(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int64] | list[int],
    feature_names: list[str] | None = None,
    pairs: list[tuple[int, int]] | None = None,
    max_pairs: int = 6,
) -> plt.Figure:
    """2D scatter plots of feature pairs colored by class label.

    :param X: Feature matrix.
    :param y: Binary class labels.
    :param feature_names: Optional names for axis labels.
    :param pairs: Specific (i, j) pairs to plot. If None, auto-selects.
    :param max_pairs: Maximum number of pairs to plot.
    :return: matplotlib Figure.
    """
    y = np.asarray(y)
    n_feat = X.shape[1]

    if pairs is None:
        all_pairs = [(i, j) for i in range(n_feat) for j in range(i + 1, n_feat)]
        pairs = all_pairs[:max_pairs]

    n = len(pairs)
    ncols = min(n, 3)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows))
    if n == 1:
        axes = np.array([axes])
    axes = np.atleast_1d(axes).flatten()

    for idx, (i, j) in enumerate(pairs):
        ax = axes[idx]
        ax.scatter(X[y == 0, i], X[y == 0, j], alpha=0.4, s=15, label='No Leak', c='steelblue')
        ax.scatter(X[y == 1, i], X[y == 1, j], alpha=0.4, s=15, label='Leak', c='tomato')
        xi = feature_names[i] if feature_names and i < len(feature_names) else f'F{i}'
        xj = feature_names[j] if feature_names and j < len(feature_names) else f'F{j}'
        ax.set_xlabel(xi)
        ax.set_ylabel(xj)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    for idx in range(len(pairs), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('Feature Scatter Plots by Class', fontsize=13)
    fig.tight_layout()
    return fig


def plot_feature_pca(
    X: npt.NDArray[np.float64],
    y: npt.NDArray[np.int64] | list[int],
    n_components: int = 2,
) -> plt.Figure:
    """PCA projection of the feature space colored by class.

    :param X: Feature matrix.
    :param y: Binary class labels.
    :param n_components: Number of PCA components (2 or 3).
    :return: matplotlib Figure.
    """
    y = np.asarray(y)
    pca = PCA(n_components=n_components)
    X_pca = pca.fit_transform(X)
    var_explained = pca.explained_variance_ratio_

    fig = plt.figure(figsize=(8, 6))
    if n_components == 3:
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1], X_pca[y == 0, 2],
                   alpha=0.4, s=15, label='No Leak', c='steelblue')
        ax.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1], X_pca[y == 1, 2],
                   alpha=0.4, s=15, label='Leak', c='tomato')
        ax.set_zlabel(f'PC3 ({var_explained[2]:.1%})')
    else:
        ax = fig.add_subplot(111)
        ax.scatter(X_pca[y == 0, 0], X_pca[y == 0, 1],
                   alpha=0.4, s=15, label='No Leak', c='steelblue')
        ax.scatter(X_pca[y == 1, 0], X_pca[y == 1, 1],
                   alpha=0.4, s=15, label='Leak', c='tomato')

    ax.set_xlabel(f'PC1 ({var_explained[0]:.1%})')
    ax.set_ylabel(f'PC2 ({var_explained[1]:.1%})')
    total_var = sum(var_explained)
    ax.set_title(f'PCA Projection (total variance explained: {total_var:.1%})')
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
