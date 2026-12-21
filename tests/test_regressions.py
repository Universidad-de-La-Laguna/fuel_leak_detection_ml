"""Regression tests: each one pins down a specific behaviour of the library."""

import ast
import os
import tempfile

import numpy as np
import pandas as pd
import pytest

from fuel_leak_detection_ml import make_seq_file, load_seq_file
from fuel_leak_detection_ml.baseline import ThresholdDetector
from fuel_leak_detection_ml.evaluation import _cutoff_f1_score
from fuel_leak_detection_ml.features import characteristics
from fuel_leak_detection_ml.training import _build_splits


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------

def _marker_seq(marker, leaksize, n_days=42, leak_start=28):
    """Sequence whose 'sales' channel encodes a unique per-pair marker."""
    leaks = [0.0] * n_days
    if leaksize:
        for d in range(leak_start, n_days):
            leaks[d] = leaksize
    return {
        'leakstart': leak_start, 'leaksize': leaksize, 'offset': 0,
        'leaks': leaks,
        'start': [1000.0] * n_days, 'final': [990.0] * n_days,
        'sales': [float(marker)] * n_days, 'theor': [995.0] * n_days,
        'varia': [-5.0 if leaksize else 0.0] * n_days,
    }


def _twin_seq_data(n_pairs):
    """Twin-structured sequence data as produced by make_seq_file."""
    return {
        'normal': [_marker_seq(i, 0) for i in range(n_pairs)],
        'constant': [_marker_seq(i, 19.2) for i in range(n_pairs)],
        'variable': [],
    }


def _marker_characteristic(window):
    return [float(window['sales'][0])]


def _synthetic_tanks_numpy(n_tanks=2, days=60):
    rng = np.random.RandomState(0)
    tanks = []
    for _ in range(n_tanks):
        sales = rng.uniform(1000, 2000, days)
        start = rng.uniform(10000, 20000, days)
        theor = start - sales
        final = theor + rng.normal(0, 10, days)
        tanks.append({
            'start': start, 'final': final, 'sales': sales,
            'theor': theor, 'varia': final - theor,
        })
    return tanks


# ----------------------------------------------------------------------
# Twin sequences must never straddle the train/test split
# ----------------------------------------------------------------------

@pytest.mark.parametrize('seed', [0, 1, 2, 3, 4])
def test_twin_sequences_never_straddle_split(seed):
    """A normal sequence and its leak twin must land on the same side."""
    seq_data = _twin_seq_data(n_pairs=8)
    rng = np.random.RandomState(seed)
    (X_train, y_train, groups, col_transform,
     train_bin, train_no_bin, tests_bin, tests_no_bin) = _build_splits(
        seq_data, 'constant', _marker_characteristic, win_size=14,
        validation_ratio=0.25, rng=rng)

    # The marker survives standardisation as a bijection, so identical
    # transformed values <=> identical markers <=> same twin pair.
    train_markers = {round(float(v), 9) for v in X_train[:, 0]}
    test_markers = {round(float(x[0][i, 0]), 9)
                    for x in tests_bin for i in range(x[0].shape[0])}
    assert not (train_markers & test_markers), (
        "test sequences share their underlying data with training sequences "
        "(twin pair straddles the split)")


def test_twin_pairs_share_groupkfold_group():
    """Twin pairs inside the training set must share a CV group id."""
    seq_data = _twin_seq_data(n_pairs=8)
    rng = np.random.RandomState(0)
    X_train, y_train, groups, *_ = _build_splits(
        seq_data, 'constant', _marker_characteristic, win_size=14,
        validation_ratio=0.25, rng=rng)
    n_train_pairs = 8 - 2  # validation_ratio 0.25 of 8 -> 2 test pairs
    assert len(set(groups.tolist())) == n_train_pairs, (
        "each twin pair must map to a single GroupKFold group; "
        f"got {len(set(groups.tolist()))} groups for {n_train_pairs} pairs")


# ----------------------------------------------------------------------
# make_seq_file must not mutate caller data (numpy input)
# ----------------------------------------------------------------------

def test_make_seq_file_does_not_mutate_numpy_input(tmp_path):
    tanks = _synthetic_tanks_numpy()
    originals = [{k: np.array(v, copy=True) for k, v in t.items()} for t in tanks]
    path = str(tmp_path / 'seq.pkl')
    make_seq_file(tanks, path, random_state=42)

    for tank, orig in zip(tanks, originals):
        for key in orig:
            np.testing.assert_array_equal(
                np.asarray(tank[key]), orig[key],
                err_msg=f"make_seq_file mutated caller's '{key}' array")

    seq_data = load_seq_file(path)
    for seq in seq_data['normal']:
        assert seq['leaksize'] == 0
        assert all(leak == 0 for leak in seq['leaks'])
    # normal sequences must not carry the injected leak: their 'varia'
    # must match the original tank data exactly
    seq0 = seq_data['normal'][0]
    off, ln = seq0['offset'], len(seq0['varia'])
    np.testing.assert_allclose(
        np.asarray(seq0['varia'], dtype=float),
        originals[0]['varia'][off:off + ln],
        err_msg="leak injection contaminated the 'normal' sequences")


# ----------------------------------------------------------------------
# CLI evaluate must pass tests_bin/tests_no_bin (indices 6 and 7)
# ----------------------------------------------------------------------

def test_cli_evaluate_uses_test_splits(monkeypatch, tmp_path):
    import importlib

    from fuel_leak_detection_ml import cli

    # NB: `import fuel_leak_detection_ml.training as x` would bind the
    # *function* `training` re-exported in __init__, not the module.
    training_mod = importlib.import_module('fuel_leak_detection_ml.training')

    sentinel = {14: tuple(f'slot{i}' for i in range(8))}
    received = {}

    monkeypatch.setattr(training_mod, 'train_test_splits',
                        lambda *a, **k: sentinel)
    monkeypatch.setattr(training_mod, 'test_model',
                        lambda mp, ws, mn, tb, tnb: received.update(
                            tests_bin=tb, tests_no_bin=tnb))

    cli.main(['evaluate', '--sequences', str(tmp_path / 'x.pkl'),
              '--model-path', str(tmp_path), '--model-name', 'Naive Bayes',
              '--win-size', '14', '--leak', 'constant', '--feature', 'variation'])

    assert received['tests_bin'] == 'slot6', (
        f"CLI evaluate passed {received['tests_bin']} as tests_bin "
        "(index 5 is train_no_bin)")
    assert received['tests_no_bin'] == 'slot7'


# ----------------------------------------------------------------------
# ThresholdDetector must learn the F1-optimal threshold with list y
# ----------------------------------------------------------------------

def test_threshold_detector_accepts_list_labels():
    rng = np.random.RandomState(0)
    # leak windows: strongly negative sums; normal: near zero
    X_leak = rng.normal(-30, 1, size=(50, 5))
    X_norm = rng.normal(0, 1, size=(50, 5))
    X = np.vstack([X_leak, X_norm])
    y_list = [1] * 50 + [0] * 50  # Python list, as the pipeline supplies

    det = ThresholdDetector().fit(X, y_list)
    det_arr = ThresholdDetector().fit(X, np.asarray(y_list))

    assert det.threshold_ == det_arr.threshold_, (
        "fit(y=list) must learn the same threshold as fit(y=ndarray)")
    # sanity: the learned threshold actually separates the classes
    preds = det.predict(X)
    assert (preds == np.asarray(y_list)).mean() > 0.95


# ----------------------------------------------------------------------
# The package must be importable on Python 3.9 (no runtime PEP 604)
# ----------------------------------------------------------------------

def test_no_runtime_pep604_unions_at_module_level():
    import fuel_leak_detection_ml
    pkg_dir = os.path.dirname(fuel_leak_detection_ml.__file__)
    offenders = []
    for fname in os.listdir(pkg_dir):
        if not fname.endswith('.py'):
            continue
        with open(os.path.join(pkg_dir, fname)) as f:
            tree = ast.parse(f.read())
        for node in tree.body:  # module level only: these run on import
            if isinstance(node, ast.Assign):
                for sub in ast.walk(node.value):
                    if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                        offenders.append(f"{fname}:{node.lineno}")
    assert not offenders, (
        f"module-level `X | Y` type unions break import on Python 3.9: {offenders}")


# ----------------------------------------------------------------------
# Excel loading must work (openpyxl declared and importable)
# ----------------------------------------------------------------------

def test_excel_dependency_available():
    import importlib.util
    assert importlib.util.find_spec('openpyxl') is not None, (
        "openpyxl missing: get_file_data() cannot read .xlsx files")
    import tomllib
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    with open(os.path.join(root, 'pyproject.toml'), 'rb') as f:
        deps = tomllib.load(f)['project']['dependencies']
    assert any(d.startswith('openpyxl') for d in deps), (
        "openpyxl not declared in pyproject.toml dependencies")


# ----------------------------------------------------------------------
# _cutoff_f1_score must return the maximum-F1 threshold despite NaNs
# ----------------------------------------------------------------------

def test_cutoff_f1_score_ignores_nan():
    # F1: [nan, 0.847, nan, 0.5, nan, 0.2] -> best threshold must be t=2
    precisions = np.array([0.0, 0.9, 0.0, 0.5, 0.0, 0.2])
    recalls = np.array([0.0, 0.8, 0.0, 0.5, 0.0, 0.2])
    thresholds = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    thr, prec, rec = _cutoff_f1_score(precisions, recalls, thresholds)
    assert thr == 2.0, f"expected max-F1 threshold 2.0, got {thr}"
    assert prec == 0.9 and rec == 0.8


def test_cutoff_f1_score_permutations():
    """NaN placement must never displace the true maximum."""
    rng = np.random.RandomState(1)
    for _ in range(20):
        n = 12
        precisions = rng.uniform(0.1, 1.0, n)
        recalls = rng.uniform(0.1, 1.0, n)
        dead = rng.choice(n, size=4, replace=False)
        precisions[dead] = 0.0
        recalls[dead] = 0.0
        thresholds = np.arange(n, dtype=float)
        f1 = 2 * precisions * recalls / np.where(
            (precisions + recalls) == 0, np.nan, precisions + recalls)
        expected = thresholds[np.nanargmax(f1)]
        thr, _, _ = _cutoff_f1_score(precisions, recalls, thresholds)
        assert thr == expected


# ----------------------------------------------------------------------
# var_over_sales must actually divide by the sales level
# ----------------------------------------------------------------------

def test_var_over_sales_differs_from_variation():
    window = {'varia': [10.0, 20.0], 'sales': [5.0, 4.0],
              'start': [0, 0], 'final': [0, 0], 'theor': [0, 0]}
    result = characteristics['var_over_sales'](window)
    assert result == [2.0, 5.0], (
        f"var_over_sales returned {result}: divisor collapsed to 1, "
        "feature degenerates to plain variation")


# ----------------------------------------------------------------------
# MALE penalty must derive from the experiment-wide max leak volume
# ----------------------------------------------------------------------

def test_male_penalty_uses_global_max_leak():
    """A false alarm on a normal sequence must cost the same as on a leak
    sequence (old per-sequence default made it ~20x cheaper)."""
    from fuel_leak_detection_ml.training import _evaluate_on_tests

    class AlwaysAlarm:
        def predict(self, X):
            return np.ones(len(X), dtype=int)

        def predict_proba(self, X):
            return np.column_stack([np.zeros(len(X)), np.ones(len(X))])

    n = 10
    X = np.zeros((n, 3))
    tests_bin = [(X, [0] * n), (X, [1] * n)]          # normal, leak
    tests_no_bin = [(X, [0.0] * n), (X, [19.2] * n)]  # leak volumes

    mae, male, _ = _evaluate_on_tests(AlwaysAlarm(), tests_bin, tests_no_bin)

    # normal sequence: every window is a false alarm; with the global
    # max leak (19.2) the per-window penalty is (19.2 + 1) * n, so
    # MALE = n * penalty / n = (19.2 + 1) * n
    assert male[0] == pytest.approx((19.2 + 1) * n), (
        f"false-alarm MALE on a normal sequence is {male[0]}: penalty was "
        "derived per-sequence (max leak 0) instead of experiment-wide")
    # leak sequence: all windows correctly flagged -> MALE 0
    assert male[1] == pytest.approx(0.0)


# ----------------------------------------------------------------------
# train_test_models must seed estimators via random_state
# ----------------------------------------------------------------------

def test_train_test_models_random_state_reproducible(tmp_path):
    from sklearn.neural_network import MLPClassifier

    from fuel_leak_detection_ml import train_test_models, train_test_splits

    tanks = _synthetic_tanks_numpy(n_tanks=2, days=70)
    path = str(tmp_path / 'seq.pkl')
    make_seq_file(tanks, path, random_state=7)

    models = {'MLP': {'model': MLPClassifier,
                      'grid': {'hidden_layer_sizes': [(3,)], 'max_iter': [80]}}}

    runs = []
    for _ in range(2):
        splits = train_test_splits(path, 'constant', 'variation',
                                   win_sizes=[5], random_state=7)
        results = train_test_models(models, splits, random_state=7)
        runs.append(results[5]['MLP']['error_MALE'])

    assert runs[0] == runs[1], (
        "two identical train_test_models(random_state=7) runs disagree: "
        "estimator seeding is not applied")


# ----------------------------------------------------------------------
# SVM grid must not carry coef0 under the RBF kernel
# ----------------------------------------------------------------------

def test_svm_grid_has_no_coef0():
    from fuel_leak_detection_ml.models import model_data

    grid = model_data['Support Vector Machine']['grid']
    grids = grid if isinstance(grid, list) else [grid]
    assert all('coef0' not in g for g in grids), (
        "coef0 is ignored by sklearn for the RBF kernel; keeping it in the "
        "grid doubles fit cost with zero effect")


# ----------------------------------------------------------------------
# No grid may carry n_jobs: it is not a hyperparameter and would pollute
# the reported best_params
# ----------------------------------------------------------------------

def test_no_grid_contains_n_jobs():
    from fuel_leak_detection_ml.models import model_data

    for name, spec in model_data.items():
        grid = spec['grid']
        grids = grid if isinstance(grid, list) else [grid]
        assert all('n_jobs' not in g for g in grids), (
            f"'{name}' grid contains n_jobs: it is a parallelism setting, "
            "not a hyperparameter, and would pollute best_params")


# ----------------------------------------------------------------------
# Tank iteration order must be deterministic
# ----------------------------------------------------------------------

def test_get_file_data_tank_order_sorted(tmp_path):
    from fuel_leak_detection_ml import get_file_data

    # Encode each tank's identity in its constant sales value; the returned
    # list order must then follow sorted tank names, not set() iteration.
    tank_sales = {'zeta': 1.0, 'alpha': 2.0, 'mike': 3.0}
    frames = [
        pd.DataFrame({
            'Tanque': name, 'Carburante': 'diesel',
            'ini': 1000.0, 'fin': 990.0, 'ven': sales,
            'teo': 990.0, 'var': 0.0,
        }, index=range(45))
        for name, sales in tank_sales.items()
    ]
    csv = tmp_path / 'station.csv'
    pd.concat(frames).to_csv(csv, index=False)

    column_map = {'start': 'ini', 'final': 'fin', 'sales': 'ven',
                  'theor': 'teo', 'varia': 'var'}
    tanks = get_file_data([str(csv)], column_map=column_map)
    order = [t['sales'][0] for t in tanks]
    expected = [tank_sales[name] for name in sorted(tank_sales)]
    assert order == expected, (
        f"tank order {order} depends on set() iteration; expected sorted "
        f"order {expected} for cross-process reproducibility")
