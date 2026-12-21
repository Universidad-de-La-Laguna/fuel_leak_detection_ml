"""Edge case tests (Stage E) to ensure robustness under boundary conditions."""

import matplotlib
matplotlib.use('Agg')

import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml.training import _make_windows, train_test_splits
from fuel_leak_detection_ml.evaluation import (
    compare_models,
    compute_sequence_detection_rate,
)
from fuel_leak_detection_ml.features import (
    _window_statistics,
    _diff_variation,
    _cumulative_variation,
    _variation,
    _agr_variation,
    _sales_variation,
    _var_over_sales,
)
from fuel_leak_detection_ml.sequences import make_seq_file


class TestWindowSize1:
    """E1: All characteristics should work with win_size=1."""

    @pytest.fixture
    def window_1day(self):
        return {
            'start': [10000.0], 'final': [9800.0], 'sales': [200.0],
            'theor': [9800.0], 'varia': [-0.5],
        }

    def test_variation(self, window_1day):
        assert _variation(window_1day) == [-0.5]

    def test_agr_variation(self, window_1day):
        assert _agr_variation(window_1day) == -0.5

    def test_sales_variation(self, window_1day):
        result = _sales_variation(window_1day)
        assert len(result) == 2  # 1 sale + 1 varia

    def test_var_over_sales(self, window_1day):
        result = _var_over_sales(window_1day)
        assert len(result) == 1

    def test_window_statistics(self, window_1day):
        result = _window_statistics(window_1day)
        assert len(result) == 8
        assert result[1] == 0.0  # std of single value = 0

    def test_diff_variation(self, window_1day):
        with pytest.raises(ValueError, match='win_size'):
            _diff_variation(window_1day)  # W-1 = 0 elements

    def test_cumulative_variation(self, window_1day):
        result = _cumulative_variation(window_1day)
        assert len(result) == 1

    def test_window_size_1_in_pipeline(self, seq_file_path):
        """variation with win_size=1 should produce valid splits."""
        splits = train_test_splits(
            seq_file_path, 'constant', 'variation', [1], random_state=42)
        X = splits[1][0]
        assert X.shape[1] == 1  # 1 feature


class TestAllSameClassData:
    """E2: Functions should handle all-same-class gracefully."""

    def test_detection_rate_all_normal(self):
        tests_bin = [
            (np.array([[0]]), [0]),
            (np.array([[0]]), [0]),
        ]
        y_preds = [np.array([0]), np.array([0])]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['n_leak_sequences'] == 0
        assert result['n_normal_sequences'] == 2
        assert result['false_alarm_rate'] == 0.0

    def test_detection_rate_all_leak(self):
        tests_bin = [
            (np.array([[1]]), [1]),
            (np.array([[1]]), [1]),
        ]
        y_preds = [np.array([1]), np.array([1])]
        result = compute_sequence_detection_rate(tests_bin, y_preds)
        assert result['n_leak_sequences'] == 2
        assert result['leak_detection_rate'] == 1.0


class TestMinimalData:
    """E3: Boundary with exactly 42 days of data."""

    def test_42_days_produces_sequences(self, tmp_path):
        rng = np.random.RandomState(42)
        tank = {
            'start': list(rng.normal(10000, 100, 42)),
            'final': list(rng.normal(9800, 100, 42)),
            'sales': list(rng.normal(200, 20, 42)),
            'theor': list(rng.normal(9800, 100, 42)),
            'varia': list(rng.normal(0, 5, 42)),
        }
        path = str(tmp_path / 'minimal.pkl')
        make_seq_file([tank], path, random_state=42)
        from fuel_leak_detection_ml import load_seq_file
        seq = load_seq_file(path)
        assert len(seq['normal']) >= 1


class TestCompareModelsEdgeCases:
    """E4: compare_models with identical or edge-case arrays."""

    def test_identical_arrays_zero_effect(self):
        a = [0.1, 0.2, 0.15, 0.3, 0.1, 0.25, 0.18, 0.22, 0.13, 0.27]
        result = compare_models(a, a, test='wilcoxon')
        assert result['effect_size'] == 0.0
        assert result['mean_diff'] == 0.0

    def test_paired_ttest_identical(self):
        a = [0.1, 0.2, 0.15]
        result = compare_models(a, a, test='paired_ttest')
        assert result['mean_diff'] == 0.0


class TestTighterAssertions:
    """E6: Tighten existing test assertions."""

    def test_feature_scale_is_preserved_until_fit(self, seq_data):
        from fuel_leak_detection_ml.training import _make_training_set
        from fuel_leak_detection_ml.features import _variation
        sequences = seq_data['normal'][:5] + seq_data['constant'][:5]
        X, _, _, _ = _make_training_set(sequences, _variation, win_size=5, rng=np.random.RandomState(7))
        doubled = [{**seq, 'varia': [2*x for x in seq['varia']]} for seq in sequences]
        XX, _, _, _ = _make_training_set(doubled, _variation, win_size=5, rng=np.random.RandomState(7))
        np.testing.assert_allclose(XX, X * 2)


def _cli_executable() -> str:
    """Resolve the fuel-leak-detect script installed alongside the running
    interpreter, falling back to PATH (e.g. system-wide installs)."""
    import shutil
    import sys
    from pathlib import Path
    candidate = Path(sys.executable).parent / 'fuel-leak-detect'
    if candidate.exists():
        return str(candidate)
    found = shutil.which('fuel-leak-detect')
    if found:
        return found
    import pytest
    pytest.skip("fuel-leak-detect entry point not installed "
                "(run `pip install -e .`)")


class TestCLISmoke:
    """E7: CLI smoke tests."""

    def test_help_exits_zero(self):
        import subprocess
        result = subprocess.run(
            [_cli_executable(), '--help'],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert 'fuel-leak-detect' in result.stdout

    def test_train_help(self):
        import subprocess
        result = subprocess.run(
            [_cli_executable(), 'train', '--help'],
            capture_output=True, text=True, timeout=10,
        )
        assert result.returncode == 0
        assert '--sequences' in result.stdout
