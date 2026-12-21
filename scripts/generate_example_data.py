#!/usr/bin/env python3
"""Generate synthetic tank inventory data for testing and demonstration.

This script generates realistic synthetic fuel tank inventory data that mimics
the structure of real gas station inventory records. The generated data can be
used to run the full fuel_leak_detection_ml pipeline without requiring real data.

The synthetic data simulates:
- Daily fuel stock levels (start/final) with realistic capacity ranges
- Daily sales drawn from a realistic distribution
- Theoretical stock and variation computed consistently
- Small random noise to simulate measurement imprecision

Usage:
    python scripts/generate_example_data.py

Output:
    data/example_sequences.pkl
"""

import os
import sys
import numpy as np

# Add the src directory to the path so we can import the library
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from fuel_leak_detection_ml import make_seq_file


def generate_synthetic_tanks(n_tanks=5, days_per_tank=180, seed=42):
    """Generate synthetic tank inventory data.

    Simulates realistic fuel tank behaviour: daily sales reduce stock,
    periodic refills restore it, and small measurement noise is added.

    :param n_tanks: Number of synthetic tanks to generate
    :param days_per_tank: Number of days of data per tank
    :param seed: Random seed for reproducibility
    :return: List of tank dictionaries with keys: start, final, sales, theor, varia
    """
    rng = np.random.RandomState(seed)
    tanks = []

    for t in range(n_tanks):
        capacity = rng.uniform(15000, 40000)  # Tank capacity in litres
        stock = rng.uniform(0.5, 0.9) * capacity  # Initial stock level

        start_levels = []
        final_levels = []
        sales_list = []
        theor_list = []
        varia_list = []

        for day in range(days_per_tank):
            # Daily sales: mean ~2000L with variation, higher on weekends
            day_of_week = day % 7
            base_sales = 2500 if day_of_week >= 5 else 1800
            daily_sales = max(0, rng.normal(base_sales, 400))

            # Refill if stock drops below 30% capacity
            if stock < 0.3 * capacity:
                stock += rng.uniform(0.4, 0.6) * capacity

            start_stock = stock
            final_stock = stock - daily_sales

            # Theoretical stock (what it should be without measurement error)
            theor_stock = start_stock - daily_sales

            # Small measurement noise (sensor imprecision)
            noise = rng.normal(0, 15)
            final_stock += noise

            # Variation = final - theoretical (should be ~0 without leaks)
            variation = final_stock - theor_stock

            start_levels.append(round(start_stock, 1))
            final_levels.append(round(final_stock, 1))
            sales_list.append(round(daily_sales, 1))
            theor_list.append(round(theor_stock, 1))
            varia_list.append(round(variation, 1))

            # Next day starts at today's final level
            stock = final_stock

        tanks.append({
            'start': start_levels,
            'final': final_levels,
            'sales': sales_list,
            'theor': theor_list,
            'varia': varia_list,
        })

    return tanks


if __name__ == '__main__':
    script_dir = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(script_dir, '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    output_path = os.path.join(data_dir, 'example_sequences.pkl')

    print("Generating synthetic tank data (5 tanks, 180 days each)...")
    tanks = generate_synthetic_tanks(n_tanks=5, days_per_tank=180, seed=42)
    print(f"  Generated {len(tanks)} tanks")
    for i, tank in enumerate(tanks):
        print(f"  Tank {i+1}: {len(tank['start'])} days")

    print(f"\nCreating sequence file at {output_path}...")
    np.random.seed(42)
    make_seq_file(tanks, output_path)
    print(f"  Done. File size: {os.path.getsize(output_path) / 1024:.1f} KB")

    # Quick validation
    from fuel_leak_detection_ml import load_seq_file
    seq = load_seq_file(output_path)
    print(f"\nSequence summary:")
    for key, seqs in seq.items():
        print(f"  {key}: {len(seqs)} sequences")
    print("\nExample data generated successfully.")
