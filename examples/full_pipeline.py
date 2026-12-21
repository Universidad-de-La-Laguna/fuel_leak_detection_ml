#!/usr/bin/env python3
"""Full pipeline example: from synthetic data to trained models and evaluation.

This script demonstrates the complete fuel_leak_detection_ml workflow:
1. Generate synthetic tank inventory data
2. Create sequence files with simulated leaks
3. Train ML models with grid search
4. Evaluate and compare model performance

It uses only synthetic data and runs in under a minute, making it suitable
for reproducibility verification.

Usage:
    python examples/full_pipeline.py
"""

import os
import sys
import tempfile

import numpy as np

# ============================================================
# Step 1: Generate synthetic tank data
# ============================================================

print("=" * 60)
print("Step 1: Generating synthetic tank inventory data")
print("=" * 60)


def generate_synthetic_tanks(n_tanks=3, days_per_tank=120, seed=42):
    """Generate realistic synthetic fuel tank inventory data."""
    rng = np.random.RandomState(seed)
    tanks = []
    for t in range(n_tanks):
        capacity = rng.uniform(15000, 40000)
        stock = rng.uniform(0.5, 0.9) * capacity
        start, final, sales, theor, varia = [], [], [], [], []

        for day in range(days_per_tank):
            day_of_week = day % 7
            base_sales = 2500 if day_of_week >= 5 else 1800
            daily_sales = max(0, rng.normal(base_sales, 400))
            if stock < 0.3 * capacity:
                stock += rng.uniform(0.4, 0.6) * capacity

            start_stock = stock
            theor_stock = start_stock - daily_sales
            noise = rng.normal(0, 15)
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


tanks = generate_synthetic_tanks(n_tanks=3, days_per_tank=120, seed=42)
print(f"Generated {len(tanks)} tanks, {len(tanks[0]['start'])} days each\n")

# ============================================================
# Step 2: Create sequence file
# ============================================================

print("=" * 60)
print("Step 2: Creating sequences with simulated leaks")
print("=" * 60)

from fuel_leak_detection_ml import make_seq_file, load_seq_file

output_dir = tempfile.mkdtemp(prefix='fuel_leak_demo_')
seq_path = os.path.join(output_dir, 'sequences.pkl')

make_seq_file(tanks, seq_path, random_state=42)

seq_data = load_seq_file(seq_path)
for leak_type, seqs in seq_data.items():
    print(f"  {leak_type}: {len(seqs)} sequences")

# ============================================================
# Step 3: Train models
# ============================================================

print(f"\n{'=' * 60}")
print("Step 3: Training models (Naive Bayes + Logistic Regression)")
print("=" * 60)

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression

from fuel_leak_detection_ml import train_test_splits, train_test_models

# Use only 2 fast models for this demo
demo_models = {
    'Naive Bayes': {'model': GaussianNB, 'grid': {}},
    'Logistic Regression': {
        'model': LogisticRegression,
        'grid': [{'C': [0.1, 1.0, 10.0], 'solver': ['liblinear']}],
    },
}

win_sizes = [5, 10]
results_dir = os.path.join(output_dir, 'results')
os.makedirs(results_dir)

# Create splits
splits = train_test_splits(
    seq_path, 'constant', 'variation',
    win_sizes=win_sizes, random_state=42,
)

print(f"  Window sizes: {win_sizes}")
for ws, split in splits.items():
    X_train = split[0]
    tests_bin = split[6]
    print(f"  win_size={ws}: {X_train.shape[0]} train samples, {len(tests_bin)} test sequences")

# Train and save
train_test_models(
    demo_models, splits,
    output_path=results_dir,
    input_file_name=seq_path,
    leak_name='constant',
    char_name='variation',
)

# ============================================================
# Step 4: Load and inspect results
# ============================================================

print(f"\n{'=' * 60}")
print("Step 4: Inspecting saved results")
print("=" * 60)

from fuel_leak_detection_ml.persistence import _load_model

exp_dir = os.path.join(results_dir, 'experiment_1')
for model_name in demo_models:
    for ws in win_sizes:
        model, info = _load_model(exp_dir, win_size=ws, model_name=model_name)
        mae = np.mean(info['error_rates']['error_MAE'])
        male = np.mean(info['error_rates']['error_MALE'])
        print(f"  {model_name} (win={ws}): best_score={info['best_score']:.4f}, "
              f"mean_MAE={mae:.4f}, mean_MALE={male:.4f}")

# ============================================================
# Step 5: Test custom characteristic
# ============================================================

print(f"\n{'=' * 60}")
print("Step 5: Using a custom feature")
print("=" * 60)

from fuel_leak_detection_ml import register_characteristic

def weighted_variation(window):
    """Custom feature: variation weighted by position in window."""
    n = len(window['varia'])
    return [v * (i + 1) / n for i, v in enumerate(window['varia'])]

register_characteristic('weighted_variation', weighted_variation)

splits_custom = train_test_splits(
    seq_path, 'constant', 'weighted_variation',
    win_sizes=[5], random_state=42,
)
print(f"  Custom feature 'weighted_variation' created {splits_custom[5][0].shape[0]} training samples")

# ============================================================
# Summary
# ============================================================

print(f"\n{'=' * 60}")
print("Pipeline complete!")
print("=" * 60)
print(f"  Output directory: {output_dir}")
print(f"  Sequence file: {seq_path}")
print(f"  Results: {exp_dir}")
print(f"\nAll results are reproducible with random_state=42")
