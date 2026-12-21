"""Training pipeline: window generation, train/test splits, and model training.

Provides the sliding-window generation, train/test split construction, and the
grid-search-based model training/evaluation used by the public ``training``,
``train_test_splits`` and ``train_test_models`` entry points. The shared
estimator-construction and per-sequence evaluation helpers are also reused by
:mod:`fuel_leak_detection_ml.evaluation`.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Iterable, Iterator
from typing import Any

import numpy as np
import numpy.typing as npt
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils import shuffle

from .evaluation import _compute_MAE_error, _compute_MALE_error, _compute_precision
from .features import characteristics
from .persistence import _create_result_subdir, _dump_model, _dump_parameters, _load_model
from .sequences import load_seq_file
from .types import (
    CharacteristicFunc,
    Forecast,
    ModelSpec,
    Sequence,
    SequenceFile,
    SplitData,
    TestSample,
    Window,
)

logger = logging.getLogger(__name__)

try:
    from tqdm import tqdm as _tqdm
except ImportError:
    _tqdm = None


def _iter_progress(
    iterable: Iterable[Any],
    desc: str | None = None,
    verbose: bool = False,
) -> Iterable[Any] | Iterator[Any]:
    """Wrap iterable with tqdm if available and verbose is True."""
    if verbose and _tqdm is not None:
        return _tqdm(iterable, desc=desc)
    return iterable


def _make_estimator(model_cls: type, random_state: int | None) -> BaseEstimator:
    """Instantiate an sklearn estimator, passing ``random_state`` when supported.

    Some estimators (e.g. ``GaussianNB``, ``KNeighborsClassifier``) do not accept
    a ``random_state`` argument. This helper inspects the constructor signature
    and only forwards the seed to estimators that declare it, so deterministic
    seeding is applied uniformly without breaking seedless estimators.

    :param model_cls: An sklearn classifier class (not an instance).
    :param random_state: Seed to forward, or None to leave the estimator unseeded.
    :return: A freshly constructed estimator instance.
    """
    if 'random_state' in inspect.signature(model_cls).parameters:
        return model_cls(random_state=random_state)
    return model_cls()


def _make_model_search(model_cls, grid, random_state, cv, scoring):
    """Fit preprocessing inside each CV fold; grids retain estimator-level names."""
    pipeline = Pipeline([('scaler', StandardScaler()),
                         ('model', _make_estimator(model_cls, random_state))])
    grids = grid if isinstance(grid, list) else [grid]
    prefixed = [{f'model__{key}': value for key, value in g.items()} for g in grids]
    return GridSearchCV(pipeline, prefixed, cv=cv, scoring=scoring,
                        return_train_score=True, error_score='raise')


def _resolve_male_penalty(
    y_leaks: list[float],
    false_alarm_penalty: float | None,
    max_leak_volume: float | None = None,
) -> float:
    """Resolve the false-alarm penalty used by the MALE metric for one sequence.

    :param y_leaks: Per-window leak volumes for the sequence (litres).
    :param false_alarm_penalty: Fixed penalty, or None to derive the default
        ``(max_leak_volume + 1) * n_windows``.
    :param max_leak_volume: Experiment-wide maximum leak volume used for the
        default penalty. If None, falls back to the sequence's own maximum.
        Deriving the penalty per sequence would make a false alarm on a
        *normal* sequence (max leak = 0) roughly ``max_leak_volume`` times
        cheaper than one on a leak sequence --- precisely the scenario the
        penalty is meant to discourage.
    :return: The penalty value to pass to ``_compute_MALE_error``.
    """
    if false_alarm_penalty is not None:
        return false_alarm_penalty
    if max_leak_volume is None:
        max_leak_volume = max(y_leaks)
    return (max_leak_volume + 1) * len(y_leaks)


def _evaluate_on_tests(
    estimator: BaseEstimator,
    tests_bin: list[TestSample],
    tests_no_bin: list[TestSample],
    false_alarm_penalty: float | None = None,
) -> tuple[list[float], list[float], list[Forecast]]:
    """Evaluate a fitted estimator on per-sequence test splits.

    Computes per-sequence MAE and MALE for a fitted estimator across all test
    sequences. This is the shared evaluation loop used by the training pipeline
    and by the evaluation protocols (``repeated_evaluation``,
    ``leave_one_tank_out``).

    :param estimator: A fitted sklearn estimator exposing ``predict`` and
        ``predict_proba``.
    :param tests_bin: List of (X_test, y_test) tuples with binary labels.
    :param tests_no_bin: List of (X_test, y_leaks) tuples with leak volumes.
    :param false_alarm_penalty: Fixed penalty for false alarms in MALE
        computation. If None, uses ``(max_leak_volume + 1) * n_windows``,
        where ``max_leak_volume`` is the maximum leak volume across *all*
        test sequences (so false alarms cost the same on normal and on leak
        sequences).
    :return: Tuple of (per-sequence MAE list, per-sequence MALE list,
        per-sequence forecast list).
    """
    max_leak_volume = max(
        (max(y_leaks) for _, y_leaks in tests_no_bin if len(y_leaks) > 0),
        default=0.0)
    y_error_mae: list[float] = []
    y_error_male: list[float] = []
    y_tests_forecasts: list[Forecast] = []
    for (x_test, y_test), (_, y_leaks) in zip(tests_bin, tests_no_bin):
        y_test_probs = estimator.predict_proba(x_test)
        y_test_pred = estimator.predict(x_test)
        y_error_mae.append(_compute_MAE_error(y_test_pred, y_test))
        penalty = _resolve_male_penalty(y_leaks, false_alarm_penalty, max_leak_volume)
        y_error_male.append(_compute_MALE_error(list(y_test_pred), y_test, y_leaks, penalty))
        y_tests_forecasts.append(
            {'y_test_probs': y_test_probs.tolist(), 'y_test_pred': y_test_pred.tolist()})
    return y_error_mae, y_error_male, y_tests_forecasts


VALID_LEAK_NAMES = {'constant', 'variable'}


def _validate_params(leak_name: str, char_name: str) -> None:
    """Validate common training parameters."""
    if leak_name not in VALID_LEAK_NAMES:
        raise ValueError(f"leak_name must be one of {VALID_LEAK_NAMES}, got '{leak_name}'")
    if char_name not in characteristics:
        raise ValueError(f"char_name must be one of {set(characteristics.keys())}, got '{char_name}'")


def _make_windows(
    sequence: Sequence,
    win_size: int,
    binary: bool = True,
    generate_all: bool = False,
) -> tuple[list[Window], list[int | float]]:
    """Create window vectors from a sequence.

    :param sequence: Input sequence as recovered from file.
    :param win_size: Integer size of window.
    :param binary: If True, leak labels are 0/1 (1 if any day in the window has a
        leak). If False, leak labels are the actual leak volume (litres) on the
        **last day** of each window (not the sum over the window), representing
        the instantaneous leak rate at the window's end. This is used for
        computing volume-weighted error metrics like MALE, where the cost of a
        missed detection grows with the per-day leak magnitude.
    :param generate_all: If True, generate all windows from potential leak start
        to the end of the sequence (used for test sets). If False, generate only
        windows up to and including the leak start day (used for training sets).
    :return: Tuple of (windows_list, leak_labels_list).
    :raises ValueError: If win_size is less than 1, or larger than the number
        of days up to and including the leak start day (no complete window
        would fit before the leak starts).
    """
    if win_size < 1:
        raise ValueError(f"win_size must be >= 1, got {win_size}")
    if win_size > sequence['leakstart'] + 1:
        raise ValueError(
            f"win_size ({win_size}) must be <= leak start day + 1 "
            f"({sequence['leakstart'] + 1}): no complete window fits before the leak starts")
    leak_start = sequence['leakstart'] - win_size + 1
    sample_length = len(sequence['leaks']) - win_size + 1
    if not generate_all:
        sample_length = min(sequence['leakstart'] + 1, sample_length)
    keys = ['start', 'final', 'sales', 'theor', 'varia']
    windows = [{key: sequence[key][t:t + win_size] for key in keys} for t in range(leak_start, sample_length)]
    leaks = [max([int(leak > 0) for leak in sequence['leaks'][t:t + win_size]])
             if binary else sequence['leaks'][t + win_size - 1] for t in range(leak_start, sample_length)]
    return windows, leaks


def _make_training_set(
    sequences: list[Sequence],
    characteristic: CharacteristicFunc,
    win_size: int,
    binary: bool = True,
    rng: np.random.RandomState | None = None,
    group_ids: list[int] | None = None,
) -> tuple[npt.NDArray[np.float64], list[int], npt.NDArray[np.int64], ColumnTransformer]:
    """Build raw feature arrays from sequences; scaling is fitted inside CV.

    :param sequences: List of sequences to process
    :param characteristic: Feature extraction function
    :param win_size: Length of the sliding window
    :param binary: True to return leak sizes as 0/1 values
    :param rng: Random state for reproducibility
    :param group_ids: Optional explicit CV group id per sequence. Sequences
        sharing an id are kept in the same GroupKFold fold (used to keep a
        normal sequence and its leak twin together). Defaults to one group
        per sequence.
    :return: Tuple of (X_train, y_train, groups, ColumnTransformer) where
        groups identifies which sequence each window originated from.
    """
    windows: list[Window] = []
    y_data: list[int | float] = []
    groups: list[int] = []
    for seq_idx, seq in enumerate(sequences):
        seq_win, seq_leak = _make_windows(seq, win_size, binary)
        windows.extend(seq_win)
        y_data.extend(seq_leak)
        gid = group_ids[seq_idx] if group_ids is not None else seq_idx
        groups.extend([gid] * len(seq_win))
    train_data = pd.DataFrame([characteristic(sample) for sample in windows])
    if train_data.empty or not np.isfinite(train_data.to_numpy(dtype=float)).all():
        raise ValueError('Feature extraction must produce at least one finite numeric feature; check win_size')
    # Retain the eight-element SplitData layout; slot 3 is now an identity
    # column adapter. Scaling belongs inside the fitted estimator pipeline.
    full_pipeline = ColumnTransformer([('num', 'passthrough', list(train_data))], remainder='drop')

    x_data = full_pipeline.fit_transform(train_data)
    random_seed = rng.randint(0, 2**31) if rng is not None else None
    x_data, y_data, groups = shuffle(x_data, y_data, groups, random_state=random_seed)

    return x_data, y_data, np.array(groups), full_pipeline


def _get_test_samples_from_seq(
    sequence: Sequence,
    column_transformer: ColumnTransformer,
    characteristic: CharacteristicFunc,
    win_size: int,
    binary: bool = True,
) -> TestSample:
    """Build raw test features using the split column adapter.

    :param sequence: Sequence dict to process
    :param column_transformer: ColumnTransformer fitted on training data
    :param characteristic: Feature extraction function
    :param win_size: Length of the sliding window
    :param binary: True to return leak sizes as 0/1 values
    :return: Tuple of (X_test, y_test)
    """
    windows, y_data = _make_windows(sequence, win_size, binary, generate_all=True)
    x_data = column_transformer.transform(pd.DataFrame([characteristic(sample) for sample in windows]))
    return x_data, y_data


def _build_splits(
    seq_data: SequenceFile,
    leak_name: str,
    characteristic: CharacteristicFunc,
    win_size: int,
    validation_ratio: float,
    rng: np.random.RandomState | None = None,
    split_by: str = "pair",
) -> SplitData:
    """Build train/test split for a single window size.

    :param seq_data: Dictionary of sequences (normal, constant, variable)
    :param leak_name: Leak type key ('constant' or 'variable')
    :param characteristic: Feature extraction function
    :param win_size: Window size
    :param validation_ratio: Fraction of data reserved for testing
    :param rng: Random state for reproducibility
    :return: Tuple of (X_train, y_train, groups, col_transform, train_bin,
        train_no_bin, tests_bin, tests_no_bin)
    """
    if rng is None:
        rng = np.random.RandomState()
    if not 0 < validation_ratio < 1:
        raise ValueError('validation_ratio must be between 0 and 1')
    if min(len(seq_data['normal']), len(seq_data[leak_name])) < 3:
        raise ValueError('At least 3 sequences of each type are required for train/test and grouped CV')
    n_test = round(len(seq_data['normal']) * validation_ratio)
    # Guarantee at least 1 sequence of each type in both train and test
    n_test = max(1, min(n_test, len(seq_data['normal']) - 2, len(seq_data[leak_name]) - 2))

    # make_seq_file builds each leak sequence as a modified copy of the
    # normal sequence at the same index (same tank and offset; identical on
    # all pre-leak days). Shuffling the two lists independently would place
    # sequences in the test set whose twins remain in training, leaking test
    # data into training. A shared permutation keeps each twin pair on the
    # same side of the split, and a shared CV group id keeps it in the same
    # GroupKFold fold. Note that sequences from the same tank at overlapping
    # offsets still share raw days across the split; use leave_one_tank_out()
    # for a fully tank-disjoint evaluation.
    paired = len(seq_data['normal']) == len(seq_data[leak_name])
    if paired:
        perm = rng.permutation(len(seq_data['normal']))
        normal_seqs = [seq_data['normal'][i] for i in perm]
        leak_seqs = [seq_data[leak_name][i] for i in perm]
    else:  # custom sequence file without the twin structure
        normal_seqs = list(seq_data['normal'])
        leak_seqs = list(seq_data[leak_name])
        rng.shuffle(normal_seqs)
        rng.shuffle(leak_seqs)

    if split_by not in {'pair', 'tank'}:
        raise ValueError("split_by must be 'pair' or 'tank'")
    if split_by == 'tank':
        if not paired or any('tank_id' not in seq for seq in seq_data['normal'] + seq_data[leak_name]):
            raise ValueError('Tank splitting requires paired sequences with tank_id; regenerate sequence file')
        if any((a['tank_id'], a['offset']) != (b['tank_id'], b['offset'])
               for a, b in zip(seq_data['normal'], seq_data[leak_name])):
            raise ValueError('Normal/leak sequences must have matching tank_id and offset')
        tank_ids = sorted({seq['tank_id'] for seq in seq_data['normal']})
        if len(tank_ids) < 3:
            raise ValueError('Tank holdout with inner grouped CV requires at least 3 tanks')
        n_test_tanks = max(1, min(round(len(tank_ids) * validation_ratio), len(tank_ids) - 2))
        held_out = set(rng.permutation(tank_ids)[-n_test_tanks:])
        train_idx = [i for i, seq in enumerate(seq_data['normal']) if seq['tank_id'] not in held_out]
        test_idx = [i for i, seq in enumerate(seq_data['normal']) if seq['tank_id'] in held_out]
        order = train_idx + test_idx
        normal_seqs = [seq_data['normal'][i] for i in order]
        leak_seqs = [seq_data[leak_name][i] for i in order]
        n_test = len(test_idx)
    n_train = len(normal_seqs) - n_test
    group_ids = ([seq['tank_id'] for seq in normal_seqs[:-n_test]] * 2
                 if split_by == 'tank' else (list(range(n_train)) * 2 if paired else None))
    X_train, y_train, groups, col_transform = _make_training_set(
        normal_seqs[:-n_test] + leak_seqs[:-n_test],
        characteristic, win_size, binary=True, rng=rng, group_ids=group_ids)

    train_bin = [_get_test_samples_from_seq(seq, col_transform, characteristic, win_size, binary=True)
                 for seq in normal_seqs[:-n_test] + leak_seqs[:-n_test]]
    train_no_bin = [_get_test_samples_from_seq(seq, col_transform, characteristic, win_size, binary=False)
                    for seq in normal_seqs[:-n_test] + leak_seqs[:-n_test]]

    tests_bin = [_get_test_samples_from_seq(seq, col_transform, characteristic, win_size, binary=True)
                 for seq in normal_seqs[-n_test:] + leak_seqs[-n_test:]]
    tests_no_bin = [_get_test_samples_from_seq(seq, col_transform, characteristic, win_size, binary=False)
                    for seq in normal_seqs[-n_test:] + leak_seqs[-n_test:]]

    col_transform.split_metadata_ = {
        'split_by': split_by,
        'train_sources': [{'tank_id': s.get('tank_id'), 'offset': s['offset']} for s in normal_seqs[:-n_test]],
        'test_sources': [{'tank_id': s.get('tank_id'), 'offset': s['offset']} for s in normal_seqs[-n_test:]],
    }
    return X_train, y_train, groups, col_transform, train_bin, train_no_bin, tests_bin, tests_no_bin


def _evaluate_models_on_splits(
    model_data: dict[str, ModelSpec],
    X_train: npt.NDArray[np.float64],
    y_train: list[int],
    groups: npt.NDArray[np.int64],
    tests_bin: list[TestSample],
    tests_no_bin: list[TestSample],
    result_path: str | None,
    win_size: int,
    scoring: str = 'roc_auc',
    verbose: bool = False,
    false_alarm_penalty: float | None = None,
    random_state: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Train and evaluate all models on a single set of splits.

    :param model_data: Dictionary of models and grid parameters
    :param X_train: Training feature matrix
    :param y_train: Training labels
    :param groups: Sequence origin IDs for each training window (for GroupKFold)
    :param tests_bin: List of (X_test, y_test) tuples with binary labels
    :param tests_no_bin: List of (X_test, y_leaks) tuples with leak volumes
    :param result_path: Directory to save results (None to skip saving)
    :param win_size: Window size (for file naming)
    :param scoring: Scoring metric for GridSearchCV
    :param verbose: If True, show progress bar (requires tqdm)
    :param false_alarm_penalty: Fixed penalty for false alarms in MALE computation.
        If None, uses ``(max_leak_volume + 1) * n_windows`` per sequence.
    :param random_state: Random seed forwarded to each estimator that accepts
        one. None leaves seed-aware estimators unseeded.
    :return: Dictionary mapping model names to result dicts with keys:

        - ``best_params``: best hyperparameters found by GridSearchCV
        - ``best_score``: best cross-validated score
        - ``error_MAE``: list of per-sequence MAE values
        - ``error_MALE``: list of per-sequence MALE values
        - ``train_auc``: training-set ROC-AUC from cross-validated probabilities
        - ``train_accepted``: whether the training-set precision metrics pass
          the acceptance criterion
    """
    n_groups = len(np.unique(groups))
    n_cv_splits = min(5, n_groups)
    if n_cv_splits < 2:
        raise ValueError('At least 2 independent groups are required for cross-validation')
    cv = GroupKFold(n_splits=n_cv_splits)
    results: dict[str, dict[str, Any]] = {}

    for name in _iter_progress(list(model_data.keys()), desc=f'win={win_size}', verbose=verbose):
        logger.info('Running combination %s, win_size=%d...', name, win_size)
        model_gs = _make_model_search(model_data[name]['model'], model_data[name]['grid'],
                                     random_state, cv, scoring)
        model_gs.fit(X_train, y_train, groups=groups)
        clone_clf = clone(model_gs.best_estimator_)
        y_train_probs = cross_val_predict(clone_clf, X_train, y_train, cv=cv, groups=groups, method='predict_proba')

        # Compute training-set precision metrics using cross-validated probabilities
        train_metrics, train_accepted = _compute_precision(y_train, y_train_probs)
        logger.info('  Train AUC=%.4f, accepted=%s', train_metrics[0], train_accepted)

        y_error_MAE, y_error_MALE, y_tests_forecasts = _evaluate_on_tests(
            model_gs.best_estimator_, tests_bin, tests_no_bin, false_alarm_penalty)

        logger.info('  MAE:  %s', y_error_MAE)
        logger.info('  MALE: %s', y_error_MALE)

        results[name] = {
            'best_params': {k.removeprefix('model__'): v for k, v in model_gs.best_params_.items()},
            'best_score': model_gs.best_score_,
            'error_MAE': y_error_MAE,
            'error_MALE': y_error_MALE,
            'train_auc': train_metrics[0],
            'train_accepted': train_accepted,
        }

        if result_path is not None:
            _dump_model(result_path, model_gs, win_size, name,
                        error_rates={'error_MAE': y_error_MAE, 'error_MALE': y_error_MALE},
                        data={'tests_bin': tests_bin, 'tests_no_bin': tests_no_bin,
                              'y_tests_forecasts': y_tests_forecasts,
                              'train_metrics': train_metrics,
                              'train_accepted': train_accepted,
                              'feature_space': 'raw',
                              'false_alarm_penalty': false_alarm_penalty})

    return results


def training(
    input_file_name: str,
    leak_name: str,
    char_name: str,
    model_data: dict[str, ModelSpec],
    output_path: str | None = None,
    validation_ratio: float = 0.1,
    win_sizes: list[int] | None = None,
    scoring: str = 'roc_auc',
    random_state: int | None = None,
    verbose: bool = False,
    false_alarm_penalty: float | None = None,
) -> dict[int, dict[str, dict[str, Any]]]:
    """Full training pipeline: load data, split, train, evaluate, and save.

    :param input_file_name: Path to the sequence file
    :param leak_name: Type of leak ('constant' or 'variable')
    :param char_name: Feature name (key in characteristics dict)
    :param model_data: Dictionary of models and grid parameters
    :param output_path: Directory to save results (None to skip saving)
    :param validation_ratio: Fraction of data reserved for testing
    :param win_sizes: List of integer window sizes
    :param scoring: Scoring metric for GridSearchCV
    :param random_state: Seed for reproducibility. None uses numpy's global state.
    :param verbose: If True, show progress bar (requires tqdm)
    :param false_alarm_penalty: Fixed penalty for false alarms in MALE computation.
        If None, uses ``(max_leak_volume + 1) * n_windows`` per sequence.
    :return: Dictionary mapping ``win_size`` to a dict of model results
        (same structure as :func:`train_test_models`). Each model result has
        keys: ``best_params``, ``best_score``, ``error_MAE``, ``error_MALE``,
        ``train_auc``, ``train_accepted``.
    :raises ValueError: If ``leak_name`` or ``char_name`` is invalid.
    """
    _validate_params(leak_name, char_name)
    rng = np.random.RandomState(random_state)
    if win_sizes is None:
        win_sizes = [1, 5, 8, 11, 14]
    seq_data = load_seq_file(input_file_name)
    characteristic = characteristics[char_name]

    result_path = _create_result_subdir(output_path) if output_path is not None else None
    if result_path is not None:
        _dump_parameters(result_path, input_file_name, leak_name, char_name,
                         {'model_data': model_data, 'validation_ratio': validation_ratio, 'win_sizes': win_sizes,
                          'random_state': random_state, 'scoring': scoring,
                          'false_alarm_penalty': false_alarm_penalty})

    all_results: dict[int, dict[str, dict[str, Any]]] = {}
    for win_size in win_sizes:
        X_train, y_train, groups, col_transform, train_bin, train_no_bin, tests_bin, tests_no_bin = \
            _build_splits(seq_data, leak_name, characteristic, win_size, validation_ratio,
                          np.random.RandomState(random_state))

        model_rs = random_state if random_state is not None else rng.randint(0, 2**31)
        all_results[win_size] = _evaluate_models_on_splits(
            model_data, X_train, y_train, groups, tests_bin, tests_no_bin,
            result_path, win_size, scoring, verbose, false_alarm_penalty, model_rs)

    return all_results


def train_test_splits(
    input_file_name: str,
    leak_name: str,
    char_name: str,
    win_sizes: list[int],
    validation_ratio: float = 0.1,
    random_state: int | None = None,
    split_by: str = "pair",
) -> dict[int, SplitData]:
    """Generate train/test splits for multiple window sizes without training.

    :param input_file_name: Path to the sequence file
    :param leak_name: Type of leak ('constant' or 'variable')
    :param char_name: Feature name (key in characteristics dict)
    :param win_sizes: List of integer window sizes
    :param validation_ratio: Fraction of data reserved for testing
    :param random_state: Seed for reproducibility. None uses numpy's global state.
    :param split_by: "pair" keeps twins together; "tank" holds out whole tanks
        and groups inner CV by tank (requires at least 3 tanks).
    :return: Dictionary of splits keyed by window size
    :raises ValueError: If ``leak_name`` or ``char_name`` is invalid.
    """
    _validate_params(leak_name, char_name)
    seq_data = load_seq_file(input_file_name)
    characteristic = characteristics[char_name]

    splits_per_win_size: dict[int, SplitData] = {}
    for win_size in win_sizes:
        splits_per_win_size[win_size] = _build_splits(
            seq_data, leak_name, characteristic, win_size, validation_ratio,
            np.random.RandomState(random_state), split_by=split_by)

    return splits_per_win_size


def train_test_models(
    model_data: dict[str, ModelSpec],
    splits: dict[int, SplitData],
    output_path: str | None = None,
    input_file_name: str | None = None,
    leak_name: str | None = None,
    char_name: str | None = None,
    validation_ratio: float = 0.1,
    scoring: str = 'roc_auc',
    verbose: bool = False,
    false_alarm_penalty: float | None = None,
    random_state: int | None = None,
) -> dict[int, dict[str, dict[str, Any]]]:
    """Train and evaluate models on pre-computed splits.

    :param model_data: Dictionary of models and grid parameters
    :param splits: Dictionary of splits per window size (from train_test_splits)
    :param output_path: Directory to save results (None to skip saving)
    :param input_file_name: Path to the sequence file (required if output_path is set)
    :param leak_name: Leak type name (required if output_path is set)
    :param char_name: Feature name (required if output_path is set)
    :param validation_ratio: Fraction of data reserved for testing
    :param scoring: Scoring metric for GridSearchCV
    :param false_alarm_penalty: Fixed penalty for false alarms in MALE computation.
        If None, uses ``(max_leak_volume + 1) * n_windows``, with the maximum
        leak volume taken across all test sequences.
    :param random_state: Seed forwarded to every estimator that accepts one
        (RF, GB, MLP, SVM, ...). None leaves stochastic estimators unseeded,
        so two identical calls may return different models/metrics.
    :return: Dictionary mapping ``win_size`` to a dict of model results.
        Each model result has keys: ``best_params``, ``best_score``,
        ``error_MAE``, ``error_MALE``, ``train_auc``, ``train_accepted``.
    :raises ValueError: If ``output_path`` is set but ``input_file_name``,
        ``leak_name`` or ``char_name`` is missing.
    """
    if (output_path is not None) and (input_file_name is None or leak_name is None or char_name is None):
        raise ValueError("If output_path is defined, you must also define input_file_name, leak_name and char_name")

    result_path = _create_result_subdir(output_path) if output_path is not None else None
    if result_path is not None:
        _dump_parameters(result_path, input_file_name, leak_name, char_name,
                         {'model_data': model_data, 'validation_ratio': validation_ratio,
                          'win_sizes': list(splits.keys()), 'random_state': random_state,
                          'scoring': scoring, 'false_alarm_penalty': false_alarm_penalty,
                          'splits': {str(w): getattr(data[3], 'split_metadata_', {}) for w, data in splits.items()}})

    all_results: dict[int, dict[str, dict[str, Any]]] = {}
    for win_size in splits.keys():
        (X_train, y_train, groups, col_transform, train_bin, train_no_bin, tests_bin, tests_no_bin) = splits[win_size]
        all_results[win_size] = _evaluate_models_on_splits(
            model_data, X_train, y_train, groups, tests_bin, tests_no_bin,
            result_path, win_size, scoring, verbose, false_alarm_penalty,
            random_state)

    return all_results


def test_model(
    model_path: str,
    win_size: int,
    model_name: str,
    tests_bin: list[TestSample] | None = None,
    tests_no_bin: list[TestSample] | None = None,
) -> dict[str, Any]:
    """Evaluate a trusted saved pipeline on its archived test set by default.

    Optional paired test arrays must contain RAW extracted features (v1.1+).
    Saved joblib files must come from a trusted source. The stored MALE penalty
    is reused; no split or scaler is reconstructed.
    """
    model, info = _load_model(model_path, win_size, model_name)
    data = info['data']
    if data.get('feature_space') != 'raw':
        raise ValueError('Legacy model lacks a complete pipeline; retrain with version 1.1 or later')
    if (tests_bin is None) != (tests_no_bin is None):
        raise ValueError('Provide both binary and volume-labelled test arrays, or neither')
    if tests_bin is None:
        tests_bin = [(np.asarray(x), y) for x, y in data['tests_bin']]
        tests_no_bin = [(np.asarray(x), y) for x, y in data['tests_no_bin']]
    mae, male, forecasts = _evaluate_on_tests(
        model, tests_bin, tests_no_bin, data.get('false_alarm_penalty'))
    return {'error_MAE': mae, 'error_MALE': male,
            'mean_MAE': float(np.mean(mae)), 'mean_MALE': float(np.mean(male)),
            'forecasts': forecasts}
