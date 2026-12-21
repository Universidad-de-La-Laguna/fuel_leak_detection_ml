"""Shared fixtures for fuel_leak_detection_ml tests."""

import os
import pickle
import tempfile

import numpy as np
import pytest


@pytest.fixture
def synthetic_tanks():
    """Generate minimal synthetic tank inventory data (2 tanks, 100 days each).

    Produces realistic-looking data where:
    - Stock levels start high and decrease with sales
    - Periodic refills keep the tank from emptying
    - Small random noise simulates measurement imprecision
    - Variation = final - theoretical (close to 0 without leaks)
    """
    rng = np.random.RandomState(42)
    tanks = []
    for _ in range(2):
        capacity = 20000.0
        stock = 0.7 * capacity
        start, final, sales, theor, varia = [], [], [], [], []

        for day in range(100):
            daily_sales = max(0.0, rng.normal(1500, 300))
            if stock < 0.3 * capacity:
                stock += 0.5 * capacity
            start_stock = stock
            theor_stock = start_stock - daily_sales
            noise = rng.normal(0, 10)
            final_stock = theor_stock + noise
            variation = final_stock - theor_stock

            start.append(round(start_stock, 1))
            final.append(round(final_stock, 1))
            sales.append(round(daily_sales, 1))
            theor.append(round(theor_stock, 1))
            varia.append(round(variation, 1))
            stock = final_stock

        tanks.append({
            'start': start, 'final': final, 'sales': sales,
            'theor': theor, 'varia': varia,
        })
    return tanks


@pytest.fixture
def seq_file_path(synthetic_tanks, tmp_path):
    """Create a temporary sequence file from synthetic tanks and return its path."""
    from fuel_leak_detection_ml.sequences import make_seq_file

    path = str(tmp_path / 'test_sequences.pkl')
    make_seq_file(synthetic_tanks, path, random_state=42)
    return path


@pytest.fixture
def seq_data(seq_file_path):
    """Load and return sequence data from the temporary sequence file."""
    from fuel_leak_detection_ml.sequences import load_seq_file
    return load_seq_file(seq_file_path)


@pytest.fixture
def sample_normal_sequence(seq_data):
    """Return a single normal (no-leak) sequence."""
    return seq_data['normal'][0]


@pytest.fixture
def sample_constant_sequence(seq_data):
    """Return a single constant-leak sequence."""
    return seq_data['constant'][0]


@pytest.fixture
def sample_window():
    """Return a minimal window dict for testing characteristic functions."""
    return {
        'start': [10000.0, 9800.0, 9600.0],
        'final': [9800.0, 9600.0, 9400.0],
        'sales': [200.0, 200.0, 200.0],
        'theor': [9800.0, 9600.0, 9400.0],
        'varia': [-0.5, 0.3, -0.2],
    }
