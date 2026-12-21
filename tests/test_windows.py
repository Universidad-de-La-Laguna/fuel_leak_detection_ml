"""Tests for window generation and training set construction."""

import numpy as np
import pytest

from fuel_leak_detection_ml.training import (
    _make_windows,
    _make_training_set,
    _get_test_samples_from_seq,
)
from fuel_leak_detection_ml.features import _variation


class TestMakeWindows:
    """Tests for _make_windows()."""

    def test_returns_tuple(self, sample_normal_sequence):
        windows, leaks = _make_windows(sample_normal_sequence, win_size=5)
        assert isinstance(windows, list)
        assert isinstance(leaks, list)

    def test_windows_have_correct_keys(self, sample_normal_sequence):
        windows, _ = _make_windows(sample_normal_sequence, win_size=5)
        for w in windows:
            assert set(w.keys()) == {'start', 'final', 'sales', 'theor', 'varia'}

    def test_window_values_have_correct_length(self, sample_normal_sequence):
        win_size = 5
        windows, _ = _make_windows(sample_normal_sequence, win_size=win_size)
        for w in windows:
            for key in ['start', 'final', 'sales', 'theor', 'varia']:
                assert len(w[key]) == win_size

    def test_normal_sequence_binary_leaks_all_zero(self, sample_normal_sequence):
        _, leaks = _make_windows(sample_normal_sequence, win_size=5, binary=True)
        assert all(l == 0 for l in leaks)

    def test_constant_sequence_has_leak_labels(self, sample_constant_sequence):
        _, leaks = _make_windows(sample_constant_sequence, win_size=5,
                                  binary=True, generate_all=True)
        # At least some windows should have leak=1
        assert any(l == 1 for l in leaks)

    def test_binary_labels_are_0_or_1(self, sample_constant_sequence):
        _, leaks = _make_windows(sample_constant_sequence, win_size=5,
                                  binary=True, generate_all=True)
        assert all(l in (0, 1) for l in leaks)

    def test_non_binary_returns_leak_values(self, sample_constant_sequence):
        _, leaks = _make_windows(sample_constant_sequence, win_size=5,
                                  binary=False, generate_all=True)
        # Non-binary should have actual leak values (not just 0/1)
        leak_start = sample_constant_sequence['leakstart']
        # Some leaks should be > 0 and not necessarily 1
        nonzero = [l for l in leaks if l > 0]
        assert len(nonzero) > 0

    def test_generate_all_produces_more_windows(self, sample_constant_sequence):
        w_partial, _ = _make_windows(sample_constant_sequence, win_size=5, generate_all=False)
        w_all, _ = _make_windows(sample_constant_sequence, win_size=5, generate_all=True)
        assert len(w_all) >= len(w_partial)

    def test_win_size_larger_than_leak_start_raises(self, sample_constant_sequence):
        """win_size beyond leakstart+1 must fail fast with an explicit message."""
        leakstart = sample_constant_sequence['leakstart']
        with pytest.raises(ValueError, match=r'must be <= leak start day \+ 1'):
            _make_windows(sample_constant_sequence, win_size=leakstart + 2)

    def test_win_size_equal_to_leak_start_plus_one_works(self, sample_constant_sequence):
        """Boundary case win_size == leakstart+1 is still valid."""
        leakstart = sample_constant_sequence['leakstart']
        windows, leaks = _make_windows(sample_constant_sequence, win_size=leakstart + 1)
        assert len(windows) == len(leaks) > 0

    def test_window_size_1(self, sample_normal_sequence):
        windows, leaks = _make_windows(sample_normal_sequence, win_size=1)
        for w in windows:
            for key in ['start', 'final', 'sales', 'theor', 'varia']:
                assert len(w[key]) == 1


class TestMakeTrainingSet:
    """Tests for _make_training_set()."""

    def test_returns_four_elements(self, seq_data):
        sequences = seq_data['normal'][:3] + seq_data['constant'][:3]
        X, y, groups, ct = _make_training_set(sequences, _variation, win_size=5)
        assert X is not None
        assert y is not None
        assert groups is not None
        assert ct is not None

    def test_x_and_y_same_length(self, seq_data):
        sequences = seq_data['normal'][:3] + seq_data['constant'][:3]
        X, y, _, _ = _make_training_set(sequences, _variation, win_size=5)
        assert X.shape[0] == len(y)

    def test_x_columns_match_window_size(self, seq_data):
        """For _variation, number of features equals win_size."""
        win_size = 5
        sequences = seq_data['normal'][:3] + seq_data['constant'][:3]
        X, _, _, _ = _make_training_set(sequences, _variation, win_size=win_size)
        assert X.shape[1] == win_size

    def test_x_preserves_raw_features(self, seq_data):
        """v1.1: split extraction must not standardize before CV."""
        sequences = seq_data['normal'][:5] + seq_data['constant'][:5]
        X, _, _, adapter = _make_training_set(sequences, _variation, win_size=5)
        from fuel_leak_detection_ml.training import _make_windows
        expected = np.array([_variation(w) for s in sequences for w in _make_windows(s, 5)[0]])
        assert sorted(map(tuple, X)) == sorted(map(tuple, expected))
        np.testing.assert_array_equal(adapter.transform(expected), expected)

    def test_binary_labels(self, seq_data):
        sequences = seq_data['normal'][:3] + seq_data['constant'][:3]
        _, y, _, _ = _make_training_set(sequences, _variation, win_size=5, binary=True)
        assert all(label in (0, 1) for label in y)

    def test_groups_track_sequence_origin(self, seq_data):
        """Groups should identify which sequence each window came from."""
        sequences = seq_data['normal'][:3] + seq_data['constant'][:3]
        _, _, groups, _ = _make_training_set(sequences, _variation, win_size=5)
        unique_groups = set(groups)
        assert len(unique_groups) == 6, f"Expected 6 unique groups (6 sequences), got {len(unique_groups)}"

    def test_groups_same_length_as_x(self, seq_data):
        sequences = seq_data['normal'][:3] + seq_data['constant'][:3]
        X, _, groups, _ = _make_training_set(sequences, _variation, win_size=5)
        assert len(groups) == X.shape[0]


class TestGetTestSamplesFromSeq:
    """Tests for _get_test_samples_from_seq()."""

    def test_returns_tuple(self, seq_data):
        sequences = seq_data['normal'][:5] + seq_data['constant'][:5]
        _, _, _, ct = _make_training_set(sequences, _variation, win_size=5)
        X, y = _get_test_samples_from_seq(seq_data['normal'][0], ct, _variation, win_size=5)
        assert X is not None
        assert y is not None

    def test_x_and_y_same_length(self, seq_data):
        sequences = seq_data['normal'][:5] + seq_data['constant'][:5]
        _, _, _, ct = _make_training_set(sequences, _variation, win_size=5)
        X, y = _get_test_samples_from_seq(seq_data['constant'][0], ct, _variation, win_size=5)
        assert X.shape[0] == len(y)

    def test_columns_match_training(self, seq_data):
        sequences = seq_data['normal'][:5] + seq_data['constant'][:5]
        X_train, _, _, ct = _make_training_set(sequences, _variation, win_size=5)
        X_test, _ = _get_test_samples_from_seq(seq_data['normal'][0], ct, _variation, win_size=5)
        assert X_test.shape[1] == X_train.shape[1]
