"""Tests for input validation across the library."""

import numpy as np
import pytest

from fuel_leak_detection_ml.sequences import make_seq_file
from fuel_leak_detection_ml.training import train_test_splits


class TestMakeSeqFileValidation:
    """Validation tests for make_seq_file()."""

    def test_empty_tanks_raises(self, tmp_path):
        with pytest.raises(ValueError, match="non-empty"):
            make_seq_file([], str(tmp_path / 'out.pkl'))

    def test_missing_keys_raises(self, tmp_path):
        bad_tank = {'start': [1.0] * 50, 'final': [1.0] * 50}  # missing sales, theor, varia
        with pytest.raises(ValueError, match="missing required keys"):
            make_seq_file([bad_tank], str(tmp_path / 'out.pkl'))

    def test_inconsistent_lengths_raises(self, tmp_path):
        bad_tank = {
            'start': [1.0] * 50,
            'final': [1.0] * 50,
            'sales': [1.0] * 49,  # one less
            'theor': [1.0] * 50,
            'varia': [1.0] * 50,
        }
        with pytest.raises(ValueError, match="inconsistent data lengths"):
            make_seq_file([bad_tank], str(tmp_path / 'out.pkl'))

    def test_too_short_data_raises(self, tmp_path):
        short_tank = {
            'start': [1.0] * 30,
            'final': [1.0] * 30,
            'sales': [1.0] * 30,
            'theor': [1.0] * 30,
            'varia': [1.0] * 30,
        }
        with pytest.raises(ValueError, match="at least 42"):
            make_seq_file([short_tank], str(tmp_path / 'out.pkl'))


class TestTrainingValidation:
    """Validation tests for training functions."""

    def test_invalid_leak_name_raises(self, seq_file_path):
        with pytest.raises(ValueError, match="leak_name"):
            train_test_splits(seq_file_path, 'invalid_leak', 'variation', [5], random_state=42)

    def test_invalid_char_name_raises(self, seq_file_path):
        with pytest.raises(ValueError, match="char_name"):
            train_test_splits(seq_file_path, 'constant', 'nonexistent_feature', [5], random_state=42)
