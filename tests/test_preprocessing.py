"""Tests for preprocessing module: imputation and outlier detection."""

import math

import numpy as np
import pandas as pd
import pytest

from fuel_leak_detection_ml.preprocessing import impute_missing_values, detect_outliers


def _make_tank(n=50, seed=42):
    rng = np.random.RandomState(seed)
    return {
        'start': list(rng.normal(10000, 100, n)),
        'final': list(rng.normal(9800, 100, n)),
        'sales': list(rng.normal(200, 20, n)),
        'theor': list(rng.normal(9800, 100, n)),
        'varia': list(rng.normal(0, 5, n)),
    }


class TestImputeMissingValues:
    def test_no_nan_returns_copy(self):
        tank = _make_tank()
        result = impute_missing_values([tank])
        assert len(result) == 1
        # Should be a copy, not the same object
        assert result[0] is not tank

    def test_linear_imputation(self):
        tank = _make_tank()
        tank['varia'][5] = float('nan')
        tank['varia'][6] = float('nan')
        result = impute_missing_values([tank], method='linear')
        assert not any(math.isnan(v) for v in result[0]['varia'])

    def test_forward_fill(self):
        tank = _make_tank()
        tank['varia'][3] = float('nan')
        result = impute_missing_values([tank], method='forward')
        assert not any(math.isnan(v) for v in result[0]['varia'])
        # Forward fill: NaN at index 3 should be replaced by value at index 2
        assert result[0]['varia'][3] == pytest.approx(tank['varia'][2])

    def test_drop_removes_nan_days(self):
        tank = _make_tank()
        original_len = len(tank['varia'])
        tank['varia'][3] = float('nan')
        result = impute_missing_values([tank], method='drop')
        assert len(result[0]['varia']) == original_len - 1

    def test_does_not_modify_original(self):
        tank = _make_tank()
        tank['varia'][3] = float('nan')
        original_val = tank['varia'][3]
        impute_missing_values([tank], method='linear')
        assert math.isnan(tank['varia'][3])  # original unchanged

    def test_unknown_method_raises(self):
        tank = _make_tank()
        tank['varia'][0] = float('nan')  # need NaN to trigger method dispatch
        with pytest.raises(ValueError, match="Unknown"):
            impute_missing_values([tank], method='magic')


class TestDetectOutliers:
    def test_no_outliers_in_normal_data(self):
        tank = _make_tank()
        df = detect_outliers([tank], threshold=5.0)  # very permissive
        assert len(df) == 0

    def test_detects_extreme_value_zscore(self):
        tank = _make_tank()
        tank['varia'][10] = 1000.0  # extreme outlier
        df = detect_outliers([tank], method='zscore', threshold=3.0)
        assert len(df) >= 1
        assert 10 in df['day'].values

    def test_detects_extreme_value_iqr(self):
        tank = _make_tank()
        tank['varia'][10] = 1000.0
        df = detect_outliers([tank], method='iqr', threshold=1.5)
        assert len(df) >= 1

    def test_detects_extreme_value_mad(self):
        tank = _make_tank()
        tank['varia'][10] = 1000.0
        df = detect_outliers([tank], method='mad', threshold=3.0)
        assert len(df) >= 1

    def test_has_expected_columns(self):
        tank = _make_tank()
        tank['varia'][10] = 1000.0
        df = detect_outliers([tank])
        for col in ['tank_id', 'day', 'value', 'method', 'threshold']:
            assert col in df.columns

    def test_empty_result_has_columns(self):
        tank = _make_tank()
        df = detect_outliers([tank], threshold=100.0)
        for col in ['tank_id', 'day', 'value', 'method', 'threshold']:
            assert col in df.columns

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown"):
            detect_outliers([_make_tank()], method='magic')

    def test_custom_column(self):
        tank = _make_tank()
        tank['sales'][5] = -99999.0
        df = detect_outliers([tank], column='sales', threshold=3.0)
        assert len(df) >= 1
