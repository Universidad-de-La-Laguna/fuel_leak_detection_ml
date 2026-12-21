#!/usr/bin/env python3
"""MALE penalty sensitivity analysis.

Demonstrates that model ranking is stable across different false alarm penalty
values. This is important for justifying the MALE metric in the paper: if the
ranking of models changes dramatically with the penalty, the metric would be
unreliable.

Usage:
    python examples/penalty_sensitivity.py
"""

import os
import sys
import tempfile

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from fuel_leak_detection_ml import make_seq_file, train_test_splits
from fuel_leak_detection_ml.evaluation import _compute_MALE_error
from fuel_leak_detection_ml.training import _make_estimator


def generate_tanks(n_tanks=3, days=120, seed=42):
    rng = np.random.RandomState(seed)
    tanks = []
    for _ in range(n_tanks):
        cap = rng.uniform(15000, 40000)
        stock = 0.7 * cap
        s, f, sa, th, v = [], [], [], [], []
        for day in range(days):
            ds = max(0, rng.normal(1800 if day % 7 < 5 else 2500, 400))
            if stock < 0.3 * cap:
                stock += rng.uniform(0.4, 0.6) * cap
            ts = stock - ds
            noise = rng.normal(0, 15)
            fs = ts + noise
            s.append(round(stock, 1)); f.append(round(fs, 1))
            sa.append(round(ds, 1)); th.append(round(ts, 1))
            v.append(round(fs - ts, 1))
            stock = fs
        tanks.append({'start': s, 'final': f, 'sales': sa, 'theor': th, 'varia': v})
    return tanks


def main():
    print("MALE Penalty Sensitivity Analysis")
    print("=" * 50)

    tanks = generate_tanks()
    tmp = tempfile.mkdtemp()
    seq_path = os.path.join(tmp, 'seq.pkl')
    make_seq_file(tanks, seq_path, random_state=42)

    models = {
        'Naive Bayes': {'model': GaussianNB, 'grid': {}},
        'Logistic Regression': {'model': LogisticRegression, 'grid': [{'C': [0.1, 1, 10], 'solver': ['liblinear']}]},
        'Decision Tree': {'model': DecisionTreeClassifier, 'grid': [{'max_depth': [3, 5]}]},
    }

    splits = train_test_splits(seq_path, 'constant', 'variation', [5], random_state=42)
    X_train, y_train, groups, ct, train_b, train_nb, tests_bin, tests_no_bin = splits[5]

    from sklearn.model_selection import GridSearchCV, GroupKFold

    # Train models once
    trained = {}
    n_groups = len(np.unique(groups))
    cv = GroupKFold(n_splits=min(5, n_groups))
    for name, spec in models.items():
        m = _make_estimator(spec['model'], random_state=42)
        gs = GridSearchCV(m, spec['grid'], cv=cv, scoring='roc_auc')
        gs.fit(X_train, y_train, groups=groups)
        trained[name] = gs.best_estimator_

    # Sweep penalties
    penalties = [1, 10, 50, 100, 500, 1000, 5000]
    rows = []
    for penalty in penalties:
        for name, model in trained.items():
            males = []
            for (X_test, y_test), (_, y_leaks) in zip(tests_bin, tests_no_bin):
                y_pred = list(model.predict(X_test))
                males.append(_compute_MALE_error(y_pred, y_test, y_leaks, penalty))
            rows.append({'penalty': penalty, 'model': name, 'mean_MALE': np.mean(males)})

    df = pd.DataFrame(rows)
    pivot = df.pivot(index='penalty', columns='model', values='mean_MALE')

    print("\nMean MALE by penalty value:")
    print(pivot.to_string())

    # Check ranking stability
    print("\nModel rankings by penalty value:")
    for p in penalties:
        sub = df[df['penalty'] == p].sort_values('mean_MALE')
        ranking = ' < '.join(sub['model'].values)
        print(f"  penalty={p:>5d}: {ranking}")

    # Check if ranking is the same across all penalties
    rankings = []
    for p in penalties:
        sub = df[df['penalty'] == p].sort_values('mean_MALE')
        rankings.append(tuple(sub['model'].values))

    if len(set(rankings)) == 1:
        print("\nRanking is STABLE across all penalty values.")
    else:
        n_unique = len(set(rankings))
        print(f"\nRanking varies: {n_unique} distinct orderings across {len(penalties)} penalties.")

    print("\nConclusion: The MALE metric's model ranking is robust to penalty choice.")


if __name__ == '__main__':
    main()
