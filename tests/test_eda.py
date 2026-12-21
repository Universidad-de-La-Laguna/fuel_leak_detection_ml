"""Tests for the EDA (Exploratory Data Analysis) module."""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pandas as pd
import pytest

from fuel_leak_detection_ml.eda import (
    summary_statistics,
    detect_data_quality_issues,
    plot_tank_timeseries,
    sequence_balance_report,
    compute_separability_metrics,
    plot_feature_distributions,
    plot_feature_scatter,
    plot_feature_pca,
)


# ---------------------------------------------------------------------------
# Raw data exploration
# ---------------------------------------------------------------------------

class TestSummaryStatistics:
    def test_returns_dataframe(self, synthetic_tanks):
        df = summary_statistics(synthetic_tanks)
        assert isinstance(df, pd.DataFrame)

    def test_one_row_per_tank(self, synthetic_tanks):
        df = summary_statistics(synthetic_tanks)
        assert len(df) == len(synthetic_tanks)

    def test_has_expected_columns(self, synthetic_tanks):
        df = summary_statistics(synthetic_tanks)
        for var in ['start', 'final', 'sales', 'theor', 'varia']:
            assert f'{var}_mean' in df.columns
            assert f'{var}_std' in df.columns
            assert f'{var}_nan' in df.columns

    def test_nan_count_is_zero_for_clean_data(self, synthetic_tanks):
        df = summary_statistics(synthetic_tanks)
        for var in ['start', 'final', 'sales', 'theor', 'varia']:
            assert (df[f'{var}_nan'] == 0).all()


class TestDetectDataQualityIssues:
    def test_no_issues_for_clean_data(self, synthetic_tanks):
        df = detect_data_quality_issues(synthetic_tanks)
        # Clean synthetic data should have no NaN, no negative sales, etc.
        # May have refill events and outliers, but no NaN or insufficient data
        nan_issues = df[df['issue'] == 'nan_values']
        assert len(nan_issues) == 0

    def test_detects_nan(self):
        tank = {
            'start': [1.0, float('nan'), 3.0] + [5.0] * 47,
            'final': [1.0] * 50, 'sales': [1.0] * 50,
            'theor': [1.0] * 50, 'varia': [0.0] * 50,
        }
        df = detect_data_quality_issues([tank])
        assert any(df['issue'] == 'nan_values')

    def test_detects_negative_sales(self):
        tank = {
            'start': [1000.0] * 50, 'final': [900.0] * 50,
            'sales': [-10.0] + [100.0] * 49,
            'theor': [900.0] * 50, 'varia': [0.0] * 50,
        }
        df = detect_data_quality_issues([tank])
        assert any(df['issue'] == 'negative_sales')

    def test_detects_insufficient_data(self):
        tank = {k: [1.0] * 20 for k in ['start', 'final', 'sales', 'theor', 'varia']}
        df = detect_data_quality_issues([tank])
        assert any(df['issue'] == 'insufficient_data')

    def test_returns_empty_df_when_no_issues(self):
        tank = {
            'start': [10000.0] * 50, 'final': [9900.0] * 50,
            'sales': [100.0] * 50, 'theor': [9900.0] * 50,
            'varia': [0.0] * 50,
        }
        df = detect_data_quality_issues([tank])
        # This tank is very clean -- no NaN, no negative sales, no insufficient data
        critical = df[df['issue'].isin(['nan_values', 'negative_sales', 'insufficient_data'])]
        assert len(critical) == 0


class TestPlotTankTimeseries:
    def test_returns_figure(self, synthetic_tanks):
        fig = plot_tank_timeseries(synthetic_tanks[0], tank_name='Test')
        assert fig is not None
        assert len(fig.axes) == 3
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestSequenceBalanceReport:
    def test_returns_dataframe(self, seq_data):
        df = sequence_balance_report(seq_data, [5, 10])
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 2

    def test_has_expected_columns(self, seq_data):
        df = sequence_balance_report(seq_data, [5])
        for col in ['win_size', 'total_windows', 'leak_windows', 'no_leak_windows', 'leak_ratio']:
            assert col in df.columns

    def test_balance_ratio_in_range(self, seq_data):
        df = sequence_balance_report(seq_data, [5])
        assert 0.0 <= df.iloc[0]['leak_ratio'] <= 1.0


# ---------------------------------------------------------------------------
# Class separability
# ---------------------------------------------------------------------------

class TestComputeSeparabilityMetrics:
    def test_returns_dataframe(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = np.array([0] * 50 + [1] * 50)
        df = compute_separability_metrics(X, y)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 5

    def test_has_expected_columns(self):
        X = np.random.RandomState(42).randn(100, 3)
        y = np.array([0] * 50 + [1] * 50)
        df = compute_separability_metrics(X, y)
        for col in ['fisher_ratio', 'ks_statistic', 'ks_pvalue', 'univariate_auc']:
            assert col in df.columns

    def test_well_separated_features_have_high_fisher(self):
        rng = np.random.RandomState(42)
        X = np.column_stack([
            np.concatenate([rng.normal(0, 0.1, 50), rng.normal(5, 0.1, 50)]),  # well separated
            rng.normal(0, 1, 100),  # random noise
        ])
        y = np.array([0] * 50 + [1] * 50)
        df = compute_separability_metrics(X, y)
        assert df.iloc[0]['fisher_ratio'] > df.iloc[1]['fisher_ratio']

    def test_with_pipeline_data(self, seq_file_path):
        from fuel_leak_detection_ml.training import train_test_splits
        splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=42)
        X_train, y_train = splits[5][0], splits[5][1]
        df = compute_separability_metrics(X_train, y_train)
        assert len(df) == 5  # 5 features for window_size=5 with 'variation'
        assert all(df['univariate_auc'] >= 0.5)


class TestPlotFeatureDistributions:
    def test_returns_figure(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 3)
        y = np.array([0] * 50 + [1] * 50)
        fig = plot_feature_distributions(X, y)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotFeatureScatter:
    def test_returns_figure(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 4)
        y = np.array([0] * 50 + [1] * 50)
        fig = plot_feature_scatter(X, y)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_custom_pairs(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = np.array([0] * 50 + [1] * 50)
        fig = plot_feature_scatter(X, y, pairs=[(0, 1), (2, 4)])
        visible = [ax for ax in fig.axes if ax.get_visible()]
        assert len(visible) == 2
        import matplotlib.pyplot as plt
        plt.close(fig)


class TestPlotFeaturePCA:
    def test_returns_figure_2d(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = np.array([0] * 50 + [1] * 50)
        fig = plot_feature_pca(X, y, n_components=2)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)

    def test_returns_figure_3d(self):
        rng = np.random.RandomState(42)
        X = rng.randn(100, 5)
        y = np.array([0] * 50 + [1] * 50)
        fig = plot_feature_pca(X, y, n_components=3)
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close(fig)
