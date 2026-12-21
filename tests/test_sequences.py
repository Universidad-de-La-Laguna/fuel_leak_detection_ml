"""Tests for sequence generation and loading (make_seq_file, load_seq_file)."""

import os
import numpy as np
import pytest

from fuel_leak_detection_ml.sequences import make_seq_file, load_seq_file


class TestMakeSeqFile:
    """Tests for make_seq_file()."""

    def test_creates_file(self, synthetic_tanks, tmp_path):
        path = str(tmp_path / 'seq.pkl')
        make_seq_file(synthetic_tanks, path, random_state=42)
        assert os.path.exists(path)
        assert os.path.getsize(path) > 0

    def test_output_has_three_sequence_types(self, seq_data):
        assert set(seq_data.keys()) == {'normal', 'constant', 'variable'}

    def test_all_types_non_empty(self, seq_data):
        for key in ['normal', 'constant', 'variable']:
            assert len(seq_data[key]) > 0, f"'{key}' sequences should not be empty"

    def test_normal_and_leak_same_count(self, seq_data):
        assert len(seq_data['normal']) == len(seq_data['constant'])
        assert len(seq_data['normal']) == len(seq_data['variable'])

    def test_sequence_length_is_sample_length(self, seq_data):
        for seq in seq_data['normal']:
            assert len(seq['start']) == 42
            assert len(seq['final']) == 42
            assert len(seq['sales']) == 42
            assert len(seq['varia']) == 42
            assert len(seq['leaks']) == 42

    def test_sequence_has_required_keys(self, seq_data):
        required = {'tank_id', 'leakstart', 'leaksize', 'offset', 'leaks',
                     'start', 'final', 'sales', 'theor', 'varia'}
        for seq in seq_data['normal']:
            assert set(seq.keys()) == required

    def test_normal_sequences_have_no_leaks(self, seq_data):
        for seq in seq_data['normal']:
            assert all(l == 0 for l in seq['leaks'])
            assert seq['leaksize'] == 0

    def test_constant_leak_values(self, seq_data):
        for seq in seq_data['constant']:
            assert seq['leaksize'] == 19.2
            leak_start = seq['leakstart']
            # Before leak start: all zeros
            assert all(l == 0 for l in seq['leaks'][:leak_start])
            # After leak start: all equal to leak_size
            assert all(l == 19.2 for l in seq['leaks'][leak_start:])

    def test_variable_leak_values_positive_after_start(self, seq_data):
        for seq in seq_data['variable']:
            leak_start = seq['leakstart']
            assert all(l == 0 for l in seq['leaks'][:leak_start])
            assert all(l > 0 for l in seq['leaks'][leak_start:])

    def test_variable_leak_values_are_not_constant(self, seq_data):
        seq = seq_data['variable'][0]
        leak_start = seq['leakstart']
        leak_values = seq['leaks'][leak_start:]
        assert len(set(leak_values)) > 1, "Variable leak values should vary"

    def test_custom_leak_size(self, synthetic_tanks, tmp_path):
        path = str(tmp_path / 'custom.pkl')
        np.random.seed(42)
        make_seq_file(synthetic_tanks, path, leak_size=10.0)
        data = load_seq_file(path)
        for seq in data['constant']:
            assert seq['leaksize'] == 10.0
            leak_start = seq['leakstart']
            assert all(l == 10.0 for l in seq['leaks'][leak_start:])

    def test_constant_leak_modifies_varia(self, seq_data):
        """Constant leak should subtract leak_size from variation each day."""
        normal = seq_data['normal'][0]
        const = seq_data['constant'][0]
        leak_start = const['leakstart']
        for day in range(leak_start, 42):
            expected_diff = -19.2
            actual_diff = const['varia'][day] - normal['varia'][day]
            assert abs(actual_diff - expected_diff) < 1e-6, \
                f"Day {day}: variation diff should be {expected_diff}, got {actual_diff}"


class TestLoadSeqFile:
    """Tests for load_seq_file()."""

    def test_roundtrip(self, synthetic_tanks, tmp_path):
        path = str(tmp_path / 'rt.pkl')
        make_seq_file(synthetic_tanks, path, random_state=42)
        loaded = load_seq_file(path)
        assert set(loaded.keys()) == {'normal', 'constant', 'variable'}

    def test_file_not_found_raises(self, tmp_path):
        with pytest.raises(FileNotFoundError):
            load_seq_file(str(tmp_path / 'nonexistent.pkl'))
