"""Tests for feature extraction (characteristic) functions."""

import pytest

from fuel_leak_detection_ml.features import (
    _agr_variation,
    _cumulative_variation,
    _diff_variation,
    _variation,
    _sales_variation,
    _var_over_sales,
    _window_statistics,
    make_filtered_agr_variation,
    characteristics,
)


class TestVariation:
    def test_returns_list(self, sample_window):
        result = _variation(sample_window)
        assert isinstance(result, list)

    def test_returns_varia_values(self, sample_window):
        result = _variation(sample_window)
        assert result == [-0.5, 0.3, -0.2]

    def test_length_matches_window(self, sample_window):
        result = _variation(sample_window)
        assert len(result) == len(sample_window['varia'])


class TestAgrVariation:
    def test_returns_scalar(self, sample_window):
        result = _agr_variation(sample_window)
        assert isinstance(result, (int, float))

    def test_is_sum_of_varia(self, sample_window):
        result = _agr_variation(sample_window)
        expected = sum(sample_window['varia'])
        assert abs(result - expected) < 1e-10

    def test_zero_for_zero_variation(self):
        window = {'varia': [0.0, 0.0, 0.0]}
        assert _agr_variation(window) == 0.0


class TestSalesVariation:
    def test_returns_list(self, sample_window):
        result = _sales_variation(sample_window)
        assert isinstance(result, list)

    def test_length_is_double_window(self, sample_window):
        result = _sales_variation(sample_window)
        assert len(result) == 2 * len(sample_window['varia'])

    def test_concatenates_sales_then_varia(self, sample_window):
        result = _sales_variation(sample_window)
        n = len(sample_window['sales'])
        assert result[:n] == sample_window['sales']
        assert result[n:] == list(sample_window['varia'])


class TestVarOverSales:
    def test_returns_list(self, sample_window):
        result = _var_over_sales(sample_window)
        assert isinstance(result, list)

    def test_length_matches_window(self, sample_window):
        result = _var_over_sales(sample_window)
        assert len(result) == len(sample_window['varia'])

    def test_division_by_negative_sales(self):
        """Sales are negative in the data (they reduce stock). Division uses max(1, -sal)."""
        window = {
            'varia': [10.0, -5.0],
            'sales': [-200.0, -100.0],
        }
        result = _var_over_sales(window)
        assert result[0] == pytest.approx(10.0 / 200.0)
        assert result[1] == pytest.approx(-5.0 / 100.0)

    def test_zero_sales_uses_floor(self):
        """When -sales <= 1, max(1, -sal) = 1, so result = varia / 1."""
        window = {
            'varia': [3.0],
            'sales': [0.0],
        }
        result = _var_over_sales(window)
        assert result[0] == pytest.approx(3.0)

    def test_positive_sales_divides_by_magnitude(self):
        """Positive sales must divide by their magnitude (regression: the old
        max(1, -sal) divisor collapsed to 1 for positive sales, degenerating
        the feature to plain variation)."""
        window = {
            'varia': [5.0],
            'sales': [200.0],
        }
        result = _var_over_sales(window)
        assert result[0] == pytest.approx(5.0 / 200.0)


class TestCharacteristicsRegistry:
    def test_all_keys_present(self):
        expected = {'variation', 'agr_variation', 'sales_variation',
                    'var_over_sales', 'filtered_agr_var',
                    'window_statistics', 'diff_variation', 'cumulative_variation'}
        assert expected.issubset(set(characteristics.keys()))

    def test_all_values_callable(self):
        for name, func in characteristics.items():
            assert callable(func), f"characteristics['{name}'] should be callable"

    def test_variation_maps_correctly(self):
        assert characteristics['variation'] is _variation

    def test_agr_variation_maps_correctly(self):
        assert characteristics['agr_variation'] is _agr_variation


class TestFilteredAgrVariation:
    """Tests for make_filtered_agr_variation factory and the registered characteristic."""

    def _make_window(self, n_days, seed=42):
        import numpy as np
        rng = np.random.RandomState(seed)
        return {
            'start': list(rng.normal(10000, 100, n_days)),
            'final': list(rng.normal(9800, 100, n_days)),
            'sales': list(rng.normal(200, 20, n_days)),
            'theor': list(rng.normal(9800, 100, n_days)),
            'varia': list(rng.normal(0, 5, n_days)),
        }

    def test_factory_returns_callable(self):
        fn = make_filtered_agr_variation(first_day=10)
        assert callable(fn)

    def test_factory_produces_3_element_result(self):
        fn = make_filtered_agr_variation(first_day=12)
        result = fn(self._make_window(20))
        assert len(result) == 3

    def test_window_too_short_raises(self):
        fn = make_filtered_agr_variation(first_day=5)
        with pytest.raises(ValueError, match="Window too short"):
            fn(self._make_window(20))  # first_day=5 < 20/2=10, but leak_days=15 > 5

    def test_default_registration_works_with_42_days(self):
        result = characteristics['filtered_agr_var'](self._make_window(42))
        assert len(result) == 3
        assert all(isinstance(v, float) for v in result)

    def test_custom_sel_feat(self):
        fn = make_filtered_agr_variation(first_day=12, sel_feat=['acc', 'acc_ld'])
        result = fn(self._make_window(20))
        assert len(result) == 2


class TestWindowStatistics:
    def test_returns_8_features(self, sample_window):
        result = _window_statistics(sample_window)
        assert len(result) == 8

    def test_mean_is_correct(self, sample_window):
        result = _window_statistics(sample_window)
        import numpy as np
        expected_mean = np.mean(sample_window['varia'])
        assert result[0] == pytest.approx(expected_mean)

    def test_range_is_max_minus_min(self, sample_window):
        result = _window_statistics(sample_window)
        assert result[4] == pytest.approx(result[3] - result[2])  # range = max - min

    def test_works_in_pipeline(self, seq_file_path):
        from fuel_leak_detection_ml.training import train_test_splits
        splits = train_test_splits(seq_file_path, 'constant', 'window_statistics', [5], random_state=42)
        X = splits[5][0]
        assert X.shape[1] == 8  # 8 statistical features


class TestDiffVariation:
    def test_returns_n_minus_1_values(self, sample_window):
        result = _diff_variation(sample_window)
        assert len(result) == len(sample_window['varia']) - 1

    def test_values_are_differences(self, sample_window):
        result = _diff_variation(sample_window)
        v = sample_window['varia']
        for i, d in enumerate(result):
            assert d == pytest.approx(v[i + 1] - v[i])

    def test_works_in_pipeline(self, seq_file_path):
        from fuel_leak_detection_ml.training import train_test_splits
        splits = train_test_splits(seq_file_path, 'constant', 'diff_variation', [5], random_state=42)
        X = splits[5][0]
        assert X.shape[1] == 4  # window_size - 1 = 4


class TestCumulativeVariation:
    def test_returns_same_length(self, sample_window):
        result = _cumulative_variation(sample_window)
        assert len(result) == len(sample_window['varia'])

    def test_last_value_is_sum(self, sample_window):
        result = _cumulative_variation(sample_window)
        assert result[-1] == pytest.approx(sum(sample_window['varia']))

    def test_monotonic_for_constant_negative(self):
        window = {'varia': [-1.0, -1.0, -1.0]}
        result = _cumulative_variation(window)
        assert result == [-1.0, -2.0, -3.0]

    def test_works_in_pipeline(self, seq_file_path):
        from fuel_leak_detection_ml.training import train_test_splits
        splits = train_test_splits(seq_file_path, 'constant', 'cumulative_variation', [5], random_state=42)
        X = splits[5][0]
        assert X.shape[1] == 5  # same as window size
