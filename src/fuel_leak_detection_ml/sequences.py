"""Sequence generation and loading for fuel leak detection.

Generates 42-day temporal sequences from tank inventory data and simulates
constant and variable volume fuel leaks, following UNE-EN 13160-5:2017.
"""

from __future__ import annotations

import pickle
from typing import Iterable

import numpy as np

from .types import SequenceFile, TankData


def make_seq_file(
    tanks: Iterable[TankData],
    file_path: str,
    leak_size: float = 19.2,
    random_start: bool = False,
    leak_start: int = 28,
    gen_sample_step: int = 14,
    sample_length: int = 42,
    detection_deadline: int = 14,
    random_state: int | None = None,
) -> None:
    """Create tank sequences file.

    :param tanks: List of processed tank data. Each item must be a dictionary of lists of numeric values,
      with the keys 'start', 'final', 'sales', 'theor' and 'varia'
    :param file_path: Path of the file to create
    :param leak_size: Numeric size of leak. The default value is 19.2 litres/day (0.8 litres/hour),
      as specified in UNE-EN 13160-5:2017 5.1.4.2.1.4
    :param random_start: True if all leaking sequences must start on a random day. False by default
    :param leak_start: First day in which leaks may start. The default value is 28,
      as specified in UNE-EN 13160-5:2017 5.1.4.2.1.1
    :param gen_sample_step: Number of days of non overlap of two generated consecutive sequences.
      The default value is 14, as specified in UNE-EN 13160-5:2017 A.2
    :param sample_length: Total length of each generated sequence.
      The default value is 42 (the leak start day plus the detection deadline)
    :param detection_deadline: Max number of days to detect leak.
      The default value is 14 (336 hours), as specified in UNE-EN 13160-5:2017 5.1.4.2.1.4
    :param random_state: Seed for reproducibility. None uses numpy's global state.
    :raises ValueError: If tanks is empty, keys are missing, lengths are inconsistent,
        or data is shorter than ``sample_length``.

    Example::

        tank = {'start': [10000.0]*60, 'final': [9800.0]*60, 'sales': [200.0]*60,
                'theor': [9800.0]*60, 'varia': [0.0]*60}
        make_seq_file([tank], 'sequences.pkl', random_state=42)
    """
    if sample_length <= 0 or gen_sample_step <= 0 or detection_deadline <= 0:
        raise ValueError('Sequence length, step and deadline must be positive')
    if not 0 <= leak_start <= sample_length - detection_deadline:
        raise ValueError('leak_start must leave the full detection_deadline within sample_length')
    if not np.isfinite(leak_size) or leak_size <= 0:
        raise ValueError('leak_size must be positive and finite')
    REQUIRED_KEYS = {'start', 'final', 'sales', 'theor', 'varia'}
    tanks = list(tanks)
    if len(tanks) == 0:
        raise ValueError("tanks must be a non-empty iterable of tank dictionaries")
    for i, tank_data in enumerate(tanks):
        missing = REQUIRED_KEYS - set(tank_data.keys())
        if missing:
            raise ValueError(f"Tank {i} is missing required keys: {missing}")
        if any(not np.isfinite(np.asarray(tank_data[key], dtype=float)).all() for key in REQUIRED_KEYS):
            raise ValueError(f'Tank {i} must contain finite numeric data; impute missing values first')
        lengths = {key: len(tank_data[key]) for key in REQUIRED_KEYS}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"Tank {i} has inconsistent data lengths: {lengths}")
        if lengths['start'] < sample_length:
            raise ValueError(
                f"Tank {i} has {lengths['start']} days of data, "
                f"but at least {sample_length} are required to generate sequences"
            )

    rng = np.random.RandomState(random_state)

    sequences: SequenceFile = {'normal': [], 'constant': [], 'variable': []}
    for tank_id, tank_data in enumerate(tanks):
        # Leakless sequences
        # list(...) forces a real copy: with numpy-array tank data a bare
        # slice would be a *view*, and the leak injection below would mutate
        # the normal sequences and the caller's arrays in place.
        noleak_seq = [
            dict([('tank_id', tank_id), ('leakstart', leak_start), ('leaksize', 0), ('offset', offset), ('leaks', [0] * sample_length)] +
                 [(key, list(values[offset:offset + sample_length])) for key, values in tank_data.items()])
            for offset in range(0, len(tank_data['final']) - sample_length + 1, gen_sample_step)]

        # Constant leak sequences
        conleak_seq = [{key: val[:] if isinstance(val, list) else val for key, val in seq.items()} for seq in noleak_seq]
        for i in range(len(conleak_seq)):
            start = rng.randint(leak_start, sample_length - detection_deadline + 1) if random_start else leak_start
            conleak_seq[i].update({'leakstart': start, 'leaksize': leak_size})
            for t, index in enumerate(range(start, sample_length)):
                conleak_seq[i]['start'][index] -= t * leak_size
                conleak_seq[i]['final'][index] -= (t + 1) * leak_size
                conleak_seq[i]['theor'][index] -= t * leak_size
                conleak_seq[i]['varia'][index] -= leak_size
                conleak_seq[i]['leaks'][index] = leak_size

        # Variable leak sequences
        varleak_seq = [{key: val[:] if isinstance(val, list) else val for key, val in seq.items()} for seq in noleak_seq]
        for i in range(len(varleak_seq)):
            start = rng.randint(leak_start, sample_length - detection_deadline + 1) if random_start else leak_start
            varleak_seq[i].update({'leakstart': start, 'leaksize': leak_size})
            start_values = varleak_seq[i]['start'][start:]
            if any(v < 0 for v in start_values):
                raise ValueError(
                    f'Negative stock level in variable leak sequence (tank has '
                    f'min stock={min(start_values):.1f}). Cannot compute sqrt.'
                )
            denominator = sum(np.sqrt(start_values))
            if denominator < 1e-3:
                raise ValueError('Zero denominator at variable leak')
            factor = leak_size * (sample_length - start) / denominator
            current_leak = 0
            for index in range(start, sample_length):
                leak_variation = np.sqrt(varleak_seq[i]['start'][index]) * factor
                varleak_seq[i]['start'][index] -= current_leak
                varleak_seq[i]['theor'][index] -= current_leak
                current_leak += leak_variation
                varleak_seq[i]['varia'][index] -= leak_variation
                varleak_seq[i]['final'][index] -= current_leak
                varleak_seq[i]['leaks'][index] = leak_variation

        sequences['normal'].extend(noleak_seq)
        sequences['constant'].extend(conleak_seq)
        sequences['variable'].extend(varleak_seq)

    with open(file_path, 'wb') as f:
        pickle.dump(sequences, f, pickle.HIGHEST_PROTOCOL)


def load_seq_file(file_path: str) -> SequenceFile:
    """Load sequences file.

    .. warning::
        This function uses ``pickle.load()`` which can execute arbitrary code.
        Only load sequence files from trusted sources. Do not load files
        downloaded from untrusted URLs or received from unknown parties.

    :param file_path: File path.
    :return: Dictionary of sequences with keys 'normal', 'constant', 'variable'.
    """
    with open(file_path, 'rb') as f:
        seq_data = pickle.load(f)
    return seq_data
