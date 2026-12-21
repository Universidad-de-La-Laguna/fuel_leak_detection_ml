"""Evaluation metrics and protocols for leak detection models.

Provides the domain-specific error metrics (MAE, MALE, compliance-days), the
threshold-selection helpers, statistical model-comparison tests, and the
repeated-split and leave-one-tank-out evaluation protocols.
"""

from __future__ import annotations

import logging
import tempfile
import warnings
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import numpy.typing as npt
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold

if TYPE_CHECKING:
    from .types import ModelSpec, TankData

logger = logging.getLogger(__name__)


def _cutoff_youdens_j(
    fpr: npt.NDArray[np.float64],
    tpr: npt.NDArray[np.float64],
    thresholds: npt.NDArray[np.float64],
) -> list[float]:
    """Find optimal threshold using Youden's J statistic (sensitivity + specificity - 1).

    :param fpr: Array of false positive rates
    :param tpr: Array of true positive rates
    :param thresholds: Array of thresholds
    :return: List of [threshold, tpr, fpr] at optimal J
    """
    j_scores = tpr - fpr
    j_ordered = sorted(zip(j_scores, thresholds, tpr, fpr))
    return [j_ordered[-1][1], j_ordered[-1][2], j_ordered[-1][3]]


def _cutoff_f1_score(
    precisions: npt.NDArray[np.float64],
    recalls: npt.NDArray[np.float64],
    thresholds: npt.NDArray[np.float64],
) -> list[float]:
    """Find optimal threshold using maximum F1 score.

    :param precisions: Array of precision values
    :param recalls: Array of recall values
    :param thresholds: Array of thresholds
    :return: List of [threshold, precision, recall] at optimal F1
    """
    with np.errstate(divide='ignore', invalid='ignore'):
        f1_scores = 2 * precisions * recalls / (precisions + recalls)
    # NaN F1 values (precision = recall = 0) must be masked *before* looking
    # for the maximum: sorting tuples that contain NaN violates comparison
    # transitivity and can return a non-maximal threshold.
    finite = np.isfinite(f1_scores)
    if not finite.any():
        raise ValueError('No threshold achieves a finite F1 score')
    best = int(np.argmax(np.where(finite, f1_scores, -np.inf)))
    return [thresholds[best], precisions[best], recalls[best]]


def _compute_precision(
    y: list[int],
    y_probs: npt.NDArray[np.float64],
    acceptance_threshold: float = 0.95,
) -> tuple[list[float], bool]:
    """Compute precision metrics at multiple thresholds (0.5, Youden's J, F1-optimal).

    :param y: Ground truth binary labels
    :param y_probs: Predicted probabilities. Expected shape ``(n, 2)`` with
        column 1 holding ``P(class=1)``. If a degenerate classifier produced
        a ``(n, 1)`` or ``(n,)`` array (e.g. a CV fold whose training set
        contained only one class), the input is promoted to ``(n, 2)`` under
        the interpretation that the provided values are ``P(class=1)``.
        This preserves the semantics of all downstream metrics.
    :param acceptance_threshold: Minimum recall and specificity for acceptance
    :return: Tuple of (metrics_list, is_accepted_bool)
    """
    y_probs = np.asarray(y_probs, dtype=float)
    if y_probs.ndim == 1:
        y_probs = np.column_stack([1.0 - y_probs, y_probs])
    elif y_probs.ndim == 2 and y_probs.shape[1] == 1:
        col = y_probs[:, 0]
        y_probs = np.column_stack([1.0 - col, col])
    fpr, tpr, thresholds = roc_curve(y, y_probs[:, 1])
    precisions, recalls, pr_thresholds = precision_recall_curve(y, y_probs[:, 1])
    thresh_j, tpr_j, fpr_j = _cutoff_youdens_j(fpr, tpr, thresholds)
    thresh_f1, p_j, r_j = _cutoff_f1_score(precisions, recalls, pr_thresholds)
    thresholds = [0.5, thresh_j, thresh_f1]
    auc = roc_auc_score(y, y_probs[:, 1])
    row: list[float] = []
    acceptance: list[bool] = []
    for t in thresholds:
        y_pred = [1 if m >= t else 0 for m in y_probs[:, 1]]
        cm = confusion_matrix(y, y_pred)
        acc = accuracy_score(y, y_pred)
        p = precision_score(y, y_pred)
        r = recall_score(y, y_pred)
        f1 = f1_score(y, y_pred)
        specificity = cm[0, 0] / (cm[0, 0] + cm[0, 1])
        acceptance.append(r >= acceptance_threshold <= specificity)
        row.extend([t, acc, p, r, specificity, f1])
    return [auc] + row[1:], any(acceptance)


def _compute_MALE_error(
    y_pred: list[int],
    y_test: list[int],
    y_leaks: list[float],
    penalty: float,
) -> float:
    """Compute Mean Accumulated Leak Error (MALE).

    A domain-specific evaluation metric that asymmetrically penalizes errors:

    - **False negatives** (missed leaks): penalized by the actual leaked volume
      at that window, reflecting the real cost of undetected fuel loss.
    - **False positives** (false alarms): penalized by a fixed ``penalty`` value,
      reflecting the operational cost of unnecessary inspections.

    .. math::

        MALE = \\frac{1}{N} \\left( \\sum_{FN} leak\\_volume_i + \\sum_{FP} penalty \\right)

    :param y_pred: Binary predicted outputs (0 = no leak, 1 = leak).
    :param y_test: Binary ground truth labels.
    :param y_leaks: Actual leak volume at each window (litres). Zero for no-leak windows.
    :param penalty: Penalty value for each false alarm (litres equivalent).
        The default in the training pipeline is ``(max_leak + 1) * n_windows``,
        which makes a single false alarm on a no-leak sequence cost more than
        the total leak volume of the sequence. This can be overridden.
    :return: MALE error value (litres per window).
    """
    error = 0.0
    for pred, truth, leak in zip(y_pred, y_test, y_leaks):
        if (pred == 0) and (truth == 1):
            error = error + leak
            continue
        if (pred == 1) and (truth == 0):
            error = error + penalty
    return error / len(y_pred)


def _compute_MAE_error(
    y_test_pred: npt.NDArray[np.int64],
    y_test: list[int],
) -> float:
    """Compute Mean Absolute Error.

    :param y_test_pred: Array of predicted values
    :param y_test: Array of ground truth values
    :return: MAE value
    """
    return sum(abs(y_test_pred - y_test)) / len(y_test_pred)


def compliance_days(
    error_by_leak_day: npt.NDArray[np.float64] | list[float],
    threshold: float = 0.05,
    detection_deadline: int = 14,
) -> int:
    """Compliance-days metric derived from UNE-EN 13160-5:2017.

    Returns the smallest number of leaking days *k* (1..``detection_deadline``)
    from which the classification error rate stays strictly below
    ``threshold`` for all subsequent days. If no such *k* exists, returns
    ``detection_deadline + 1`` as a penalty marker for non-compliance.

    The natural reading is: "how many days does the leak need to have been
    accumulating before the classifier reliably (error < ``threshold``)
    detects it?". Lower is better.

    :param error_by_leak_day: Per-leak-day error rates of length
        ``detection_deadline`` (typically 14, per the standard).
    :param threshold: Error-rate cutoff (default 0.05 per UNE-EN 13160-5).
    :param detection_deadline: Maximum leak-day count to evaluate
        (default 14 per the standard).
    :return: Integer in ``{1, ..., detection_deadline}`` if compliant, else
        ``detection_deadline + 1`` as a non-compliance penalty.
    :raises ValueError: if the input does not have exactly
        ``detection_deadline`` values.

    Example::

        from fuel_leak_detection_ml import compliance_days
        err = [0.4, 0.2, 0.1, 0.05, 0.03, 0.02, 0.01,
               0.02, 0.01, 0.01, 0.00, 0.00, 0.00, 0.00]
        compliance_days(err)  # -> 5
    """
    err = np.asarray(error_by_leak_day, dtype=float)
    if err.shape != (detection_deadline,):
        raise ValueError(
            f"Expected {detection_deadline} values, got {err.shape}"
        )
    below = err < threshold
    for k in range(1, detection_deadline + 1):
        if below[k - 1:].all():
            return k
    return detection_deadline + 1


def pairwise_holm_correction(
    raw_p_values: list[float] | npt.NDArray[np.float64],
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Apply the Holm step-down multiple-comparison correction.

    Given an array of raw p-values from a family of pre-specified pairwise
    tests, this returns the Holm-adjusted p-values and the rejection vector
    at family-wise error rate ``alpha``.

    Implements the procedure of Holm (1979). For independent or positively
    dependent test statistics the correction is uniformly more powerful
    than Bonferroni while controlling the family-wise error rate.

    :param raw_p_values: Array of raw two-sided p-values from the
        pre-specified family.
    :param alpha: Family-wise error rate (default 0.05).
    :return: Dictionary with keys
        - ``p_holm``: array of Holm-adjusted p-values (same order as input)
        - ``reject``: boolean array of rejection decisions
        - ``n_significant``: count of contrasts surviving correction
        - ``alpha``: the alpha used.

    Example::

        from fuel_leak_detection_ml import pairwise_holm_correction
        result = pairwise_holm_correction([0.001, 0.04, 0.20, 0.005])
        result['n_significant']  # -> 3
    """
    raw = np.asarray(raw_p_values, dtype=float)
    n = len(raw)
    if n == 0:
        return {"p_holm": raw, "reject": np.zeros(0, dtype=bool),
                "n_significant": 0, "alpha": float(alpha)}
    order = np.argsort(raw)
    sorted_p = raw[order]
    multipliers = np.arange(n, 0, -1, dtype=float)
    # Holm step-down: running maximum of (n - i + 1) * p_(i), then clip to 1.
    sorted_adj = np.maximum.accumulate(sorted_p * multipliers)
    sorted_adj = np.clip(sorted_adj, 0.0, 1.0)
    p_holm = np.empty_like(raw)
    p_holm[order] = sorted_adj
    reject = p_holm < alpha
    return {
        "p_holm": p_holm,
        "reject": reject,
        "n_significant": int(reject.sum()),
        "alpha": float(alpha),
    }


def compute_sequence_detection_rate(
    tests_bin: list[tuple[npt.NDArray[np.float64], list[int]]],
    y_preds: list[npt.NDArray[np.int64]],
) -> dict[str, float]:
    """Compute detection rate at the sequence level per UNE-EN 13160-5.

    A leak sequence is correctly detected if **at least one** window in the
    test portion is classified as 'leak'. A normal sequence is correctly
    classified if **all** windows are classified as 'no-leak'.

    :param tests_bin: List of (X_test, y_test) tuples with binary labels,
        one per test sequence.
    :param y_preds: List of prediction arrays, one per test sequence
        (same order as tests_bin).
    :return: Dictionary with keys:

        - ``leak_detection_rate``: fraction of leak sequences correctly detected
        - ``false_alarm_rate``: fraction of normal sequences with at least one alarm
        - ``n_leak_sequences``: total number of leak sequences
        - ``n_normal_sequences``: total number of normal sequences
        - ``correct_leak_detections``: count of correctly detected leak sequences
        - ``false_alarms``: count of normal sequences with false alarms

    Example::

        y_preds = [model.predict(X) for X, _ in tests_bin]
        rate = compute_sequence_detection_rate(tests_bin, y_preds)
        print(f"Detection: {rate['leak_detection_rate']:.0%}")
    """
    n_leak = 0
    n_normal = 0
    correct_detections = 0
    false_alarms = 0

    for (_, y_test), y_pred in zip(tests_bin, y_preds):
        has_leak = any(y == 1 for y in y_test)
        predicted_leak = any(p == 1 for p in y_pred)

        if has_leak:
            n_leak += 1
            if predicted_leak:
                correct_detections += 1
        else:
            n_normal += 1
            if predicted_leak:
                false_alarms += 1

    return {
        'leak_detection_rate': correct_detections / n_leak if n_leak > 0 else 0.0,
        'false_alarm_rate': false_alarms / n_normal if n_normal > 0 else 0.0,
        'n_leak_sequences': n_leak,
        'n_normal_sequences': n_normal,
        'correct_leak_detections': correct_detections,
        'false_alarms': false_alarms,
    }


def compute_detection_delay(
    tests_bin: list[tuple[npt.NDArray[np.float64], list[int]]],
    y_preds: list[npt.NDArray[np.int64]],
) -> dict[str, Any]:
    """Compute detection delay for correctly detected leak sequences.

    For each leak sequence that was correctly detected (at least one window
    predicted as 'leak'), computes how many windows elapsed from the first
    leak window to the first alarm.

    :param tests_bin: List of (X_test, y_test) tuples with binary labels.
    :param y_preds: List of prediction arrays, one per test sequence.
    :return: Dictionary with:

        - ``delays``: list of per-sequence delays (in windows) for detected leaks
        - ``mean_delay``: mean detection delay
        - ``median_delay``: median detection delay
        - ``n_detected``: number of leak sequences that were detected
        - ``n_missed``: number of leak sequences that were missed
    """
    delays: list[int] = []
    n_missed = 0

    for (_, y_test), y_pred in zip(tests_bin, y_preds):
        has_leak = any(y == 1 for y in y_test)
        if not has_leak:
            continue

        # Find first leak window (ground truth)
        first_leak_idx = next(i for i, y in enumerate(y_test) if y == 1)
        # Find first alarm
        alarm_indices = [i for i, p in enumerate(y_pred) if p == 1 and i >= first_leak_idx]
        if alarm_indices:
            delay = alarm_indices[0] - first_leak_idx
            delays.append(delay)
        else:
            n_missed += 1

    return {
        'delays': delays,
        'mean_delay': float(np.mean(delays)) if delays else float('nan'),
        'median_delay': float(np.median(delays)) if delays else float('nan'),
        'n_detected': len(delays),
        'n_missed': n_missed,
    }


def bootstrap_ci(
    values: npt.NDArray[np.float64] | list[float],
    confidence: float = 0.95,
    n_bootstrap: int = 1000,
    statistic: Callable = np.mean,
    random_state: int | None = None,
) -> dict[str, float]:
    """Compute bootstrap confidence interval for a statistic.

    Resamples the input values with replacement and computes the statistic
    on each resample to estimate its sampling distribution.

    :param values: Array of per-sample metric values (e.g., per-sequence MAE).
    :param confidence: Confidence level (default 0.95 for 95% CI).
    :param n_bootstrap: Number of bootstrap resamples (default 1000).
    :param statistic: Function to compute on each resample (default: np.mean).
    :param random_state: Seed for reproducibility.
    :return: Dictionary with keys:

        - ``mean``: the statistic computed on the original values
        - ``std``: standard deviation of the bootstrap distribution
        - ``ci_lower``: lower confidence-interval bound
        - ``ci_upper``: upper confidence-interval bound

    Example::

        ci = bootstrap_ci([0.12, 0.08, 0.15, 0.10, 0.09], random_state=42)
        print(f"Mean: {ci['mean']:.3f} [{ci['ci_lower']:.3f}, {ci['ci_upper']:.3f}]")

    .. note::
        With fewer than 10 samples, bootstrap CIs may be unreliable due to
        limited resampling diversity. Report sample size alongside CIs.
    """
    values = np.asarray(values)
    if len(values) < 10:
        warnings.warn(
            f"bootstrap_ci called with only {len(values)} samples. "
            f"Confidence intervals may be unreliable with fewer than 10 samples.",
            stacklevel=2,
        )
    rng = np.random.RandomState(random_state)
    boot_stats = np.array([
        statistic(rng.choice(values, size=len(values), replace=True))
        for _ in range(n_bootstrap)
    ])
    alpha = 1.0 - confidence
    ci_lower = np.percentile(boot_stats, 100 * alpha / 2)
    ci_upper = np.percentile(boot_stats, 100 * (1 - alpha / 2))
    return {
        'mean': float(statistic(values)),
        'std': float(np.std(boot_stats)),
        'ci_lower': float(ci_lower),
        'ci_upper': float(ci_upper),
    }


def compare_models(
    errors_a: npt.NDArray[np.float64] | list[float],
    errors_b: npt.NDArray[np.float64] | list[float],
    test: str = 'wilcoxon',
) -> dict[str, float | bool]:
    """Statistical comparison between two models using paired tests.

    Tests whether model A is significantly different from model B based
    on their per-sequence error values.

    :param errors_a: Per-sequence error values from model A.
    :param errors_b: Per-sequence error values from model B.
    :param test: Statistical test to use. Options:

        - ``'wilcoxon'``: Wilcoxon signed-rank test (non-parametric, recommended).
        - ``'paired_ttest'``: Paired t-test (parametric, assumes normality).

    :return: Dictionary with keys:

        - ``statistic``: the test statistic
        - ``p_value``: the test p-value
        - ``significant_at_005``: whether ``p_value < 0.05``
        - ``mean_diff``: mean of the paired differences (A - B)
        - ``effect_size``: Cohen's d effect size
    :raises ValueError: If test name is unknown or arrays have different lengths.

    Example::

        result = compare_models([0.1, 0.2, 0.15], [0.4, 0.5, 0.45], test='wilcoxon')
        print(f"p={result['p_value']:.4f}, significant={result['significant_at_005']}")
    """
    errors_a = np.asarray(errors_a, dtype=float)
    errors_b = np.asarray(errors_b, dtype=float)
    if len(errors_a) != len(errors_b):
        raise ValueError(f"Arrays must have same length: {len(errors_a)} vs {len(errors_b)}")

    diff = errors_a - errors_b
    mean_diff = float(np.mean(diff))

    # Cohen's d effect size
    pooled_std = np.sqrt((np.var(errors_a) + np.var(errors_b)) / 2)
    effect_size = float(mean_diff / pooled_std) if pooled_std > 0 else 0.0

    if test == 'wilcoxon':
        # Wilcoxon requires non-zero differences
        nonzero = diff[diff != 0]
        if len(nonzero) < 2:
            return {
                'statistic': 0.0, 'p_value': 1.0,
                'significant_at_005': False,
                'mean_diff': mean_diff, 'effect_size': effect_size,
            }
        stat, p_value = stats.wilcoxon(nonzero)
    elif test == 'paired_ttest':
        stat, p_value = stats.ttest_rel(errors_a, errors_b)
    else:
        raise ValueError(f"Unknown test '{test}'. Use 'wilcoxon' or 'paired_ttest'.")

    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant_at_005': bool(p_value < 0.05),
        'mean_diff': mean_diff,
        'effect_size': effect_size,
    }


def compare_all_models(
    error_dict: dict[str, npt.NDArray[np.float64] | list[float]],
) -> dict[str, Any]:
    """Compare multiple models simultaneously using the Friedman test.

    The Friedman test is a non-parametric alternative to repeated-measures
    ANOVA, appropriate for comparing 3+ classifiers across multiple datasets
    or sequences.

    :param error_dict: Dictionary mapping model names to arrays of per-sequence errors.
        All arrays must have the same length.
    :return: Dictionary with keys:

        - ``statistic``: the Friedman test statistic
        - ``p_value``: the test p-value
        - ``significant_at_005``: whether ``p_value < 0.05``
        - ``model_names``: list of compared model names
        - ``mean_ranks``: mapping of model name to mean rank (lower is better)
    :raises ValueError: If fewer than 3 models are provided or arrays differ in length.
    """
    names = list(error_dict.keys())
    if len(names) < 3:
        raise ValueError(f"Friedman test requires at least 3 models, got {len(names)}")

    arrays = [np.asarray(error_dict[n], dtype=float) for n in names]
    lengths = [len(a) for a in arrays]
    if len(set(lengths)) > 1:
        raise ValueError(f"All error arrays must have the same length: {dict(zip(names, lengths))}")

    stat, p_value = stats.friedmanchisquare(*arrays)

    # Compute mean ranks (lower error = better rank = rank 1)
    stacked = np.column_stack(arrays)
    ranks = np.apply_along_axis(stats.rankdata, 1, stacked)
    mean_ranks = {name: float(r) for name, r in zip(names, ranks.mean(axis=0))}

    return {
        'statistic': float(stat),
        'p_value': float(p_value),
        'significant_at_005': bool(p_value < 0.05),
        'model_names': names,
        'mean_ranks': mean_ranks,
    }


def repeated_evaluation(
    input_file_name: str,
    leak_name: str,
    char_name: str,
    model_data: dict[str, ModelSpec],
    win_sizes: list[int] | None = None,
    n_repeats: int = 10,
    validation_ratio: float = 0.1,
    scoring: str = 'roc_auc',
    false_alarm_penalty: float | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Run the training pipeline multiple times with different random splits.

    Each repetition uses a different random seed for data splitting, producing
    independent train/test partitions. Aggregates per-model metrics across all
    repetitions to estimate mean and standard deviation, addressing the question:
    "How stable are the results across different data splits?"

    :param input_file_name: Path to the sequence pickle file.
    :param leak_name: Leak type (``'constant'`` or ``'variable'``).
    :param char_name: Feature name (key in ``characteristics`` dict).
    :param model_data: Dictionary of models and grid parameters.
    :param win_sizes: List of window sizes. Default: ``[1, 5, 8, 11, 14]``.
    :param n_repeats: Number of repetitions with different random splits.
    :param validation_ratio: Fraction of data reserved for testing per split.
    :param scoring: Scoring metric for GridSearchCV.
    :param false_alarm_penalty: Fixed penalty for MALE. None uses the default.
    :param random_state: Seed for reproducibility. If an integer, repetition
        *i* uses the derived seed ``random_state + i``, giving distinct yet
        reproducible splits. If None, each repetition draws a fresh unseeded
        random state.
    :return: Dictionary with keys:

        - ``per_run``: list of dicts, one per repetition, each mapping
          ``(model_name, win_size)`` to ``{'MAE': [...], 'MALE': [...]}``.
        - ``summary``: DataFrame with columns model, win_size, mean_MAE, std_MAE,
          mean_MALE, std_MALE aggregated across all repetitions.

    :raises ValueError: If ``leak_name`` or ``char_name`` is invalid.

    Example::

        from fuel_leak_detection_ml import repeated_evaluation, model_data

        result = repeated_evaluation(
            'sequences.pkl', 'constant', 'variation', model_data,
            win_sizes=[5, 14], n_repeats=10, random_state=42,
        )
        print(result['summary'])
    """
    from .features import characteristics
    from .sequences import load_seq_file
    from .training import _build_splits, _evaluate_on_tests, _make_model_search, _validate_params

    _validate_params(leak_name, char_name)

    if win_sizes is None:
        win_sizes = [1, 5, 8, 11, 14]

    seq_data = load_seq_file(input_file_name)
    characteristic = characteristics[char_name]

    # Collect per-run results
    all_runs: list[dict[tuple[str, int], dict[str, list[float]]]] = []

    for rep in range(n_repeats):
        seed = None if random_state is None else random_state + rep
        rng = np.random.RandomState(seed)
        logger.info('Repetition %d/%d (seed=%s)', rep + 1, n_repeats, seed)

        run_results: dict[tuple[str, int], dict[str, list[float]]] = {}

        for win_size in win_sizes:
            X_train, y_train, groups, col_transform, train_bin, train_no_bin, tests_bin, tests_no_bin = \
                _build_splits(seq_data, leak_name, characteristic, win_size, validation_ratio, rng)

            n_cv = min(5, len(np.unique(groups)))
            if n_cv < 2:
                raise ValueError('At least 2 source sequence pairs are required for grouped CV')
            cv = GroupKFold(n_splits=n_cv)

            for name in model_data:
                model_gs = _make_model_search(model_data[name]['model'], model_data[name]['grid'],
                                             rng.randint(0, 2**31), cv, scoring)
                model_gs.fit(X_train, y_train, groups=groups)

                y_error_MAE, y_error_MALE, _ = _evaluate_on_tests(
                    model_gs.best_estimator_, tests_bin, tests_no_bin, false_alarm_penalty)

                run_results[(name, win_size)] = {
                    'MAE': y_error_MAE,
                    'MALE': y_error_MALE,
                }

        all_runs.append(run_results)

    # Aggregate into summary DataFrame
    summary_rows = []
    all_keys = set()
    for run in all_runs:
        all_keys.update(run.keys())

    for (model_name, win_size) in sorted(all_keys):
        mae_means = []
        male_means = []
        for run in all_runs:
            if (model_name, win_size) in run:
                mae_means.append(float(np.mean(run[(model_name, win_size)]['MAE'])))
                male_means.append(float(np.mean(run[(model_name, win_size)]['MALE'])))
        summary_rows.append({
            'model': model_name,
            'win_size': win_size,
            'mean_MAE': float(np.mean(mae_means)),
            'std_MAE': float(np.std(mae_means)),
            'mean_MALE': float(np.mean(male_means)),
            'std_MALE': float(np.std(male_means)),
            'n_runs': len(mae_means),
        })

    return {
        'per_run': all_runs,
        'summary': pd.DataFrame(summary_rows),
    }


def leave_one_tank_out(
    tanks: list[TankData],
    leak_name: str,
    char_name: str,
    model_data: dict[str, ModelSpec],
    win_sizes: list[int] | None = None,
    scoring: str = 'roc_auc',
    leak_size: float = 19.2,
    false_alarm_penalty: float | None = None,
    random_state: int | None = None,
) -> dict[str, Any]:
    """Evaluate models using leave-one-tank-out cross-validation.

    For each tank, all sequences from that tank are held out for testing while
    sequences from all other tanks are used for training. This is the strictest
    evaluation protocol because it tests generalisation to entirely unseen tanks.

    :param tanks: List of tank dictionaries (raw data, not sequences).
    :param leak_name: Leak type (``'constant'`` or ``'variable'``).
    :param char_name: Feature name (key in ``characteristics`` dict).
    :param model_data: Dictionary of models and grid parameters.
    :param win_sizes: List of window sizes. Default: ``[1, 5, 8, 11, 14]``.
    :param scoring: Scoring metric for GridSearchCV.
    :param leak_size: Leak rate in litres/day for sequence generation.
    :param false_alarm_penalty: Fixed penalty for MALE. None uses the default.
    :param random_state: Seed for reproducibility. The same seed is used for
        sequence generation and per-fold shuffling/estimator seeding across all
        folds, so the only variation between folds is the held-out tank. None
        uses an unseeded random state.
    :return: Dictionary with keys:

        - ``per_fold``: list of dicts (one per tank held out), each mapping
          ``(model_name, win_size)`` to ``{'MAE': [...], 'MALE': [...]}``.
        - ``summary``: DataFrame with mean/std aggregated across folds.
        - ``n_tanks``: Number of tanks (= number of folds).

    :raises ValueError: If ``leak_name`` or ``char_name`` is invalid.

    Example::

        result = leave_one_tank_out(
            tanks, 'constant', 'variation', model_data, win_sizes=[5, 14],
        )
        print(result['summary'])
    """
    from .features import characteristics
    from .sequences import load_seq_file, make_seq_file
    from .training import (
        _evaluate_on_tests,
        _get_test_samples_from_seq,
        _make_model_search,
        _make_training_set,
        _validate_params,
    )

    _validate_params(leak_name, char_name)

    if win_sizes is None:
        win_sizes = [1, 5, 8, 11, 14]

    characteristic = characteristics[char_name]
    n_tanks = len(tanks)
    if n_tanks < 2:
        raise ValueError('leave_one_tank_out requires at least 2 tanks')
    all_folds: list[dict] = []

    for held_out in range(n_tanks):
        logger.info('LOTO fold %d/%d (holding out tank %d)', held_out + 1, n_tanks, held_out)

        train_tanks = [t for i, t in enumerate(tanks) if i != held_out]
        test_tanks = [tanks[held_out]]

        rng = np.random.RandomState(random_state)

        with tempfile.TemporaryDirectory(prefix='leaksense_loto_') as tmp:
            from pathlib import Path
            train_path, test_path = str(Path(tmp) / 'train.pkl'), str(Path(tmp) / 'test.pkl')
            make_seq_file(train_tanks, train_path, leak_size=leak_size, random_state=random_state)
            make_seq_file(test_tanks, test_path, leak_size=leak_size, random_state=random_state)
            train_seq, test_seq = load_seq_file(train_path), load_seq_file(test_path)

        fold_results: dict = {}
        for win_size in win_sizes:
            train_seqs = train_seq['normal'] + train_seq[leak_name]
            X_train, y_train, groups, col_transform = _make_training_set(
                train_seqs, characteristic, win_size, binary=True, rng=rng,
                group_ids=list(range(len(train_seq['normal']))) * 2)

            tests_bin = [_get_test_samples_from_seq(s, col_transform, characteristic, win_size, binary=True)
                         for s in test_seq['normal'] + test_seq[leak_name]]
            tests_no_bin = [_get_test_samples_from_seq(s, col_transform, characteristic, win_size, binary=False)
                            for s in test_seq['normal'] + test_seq[leak_name]]

            if len(tests_bin) == 0:
                continue

            n_cv = min(5, len(np.unique(groups)))
            if n_cv < 2:
                raise ValueError('At least 2 source sequence pairs are required for grouped CV')
            cv = GroupKFold(n_splits=n_cv)

            for name in model_data:
                model_gs = _make_model_search(model_data[name]['model'], model_data[name]['grid'],
                                             rng.randint(0, 2**31), cv, scoring)
                model_gs.fit(X_train, y_train, groups=groups)

                y_error_MAE, y_error_MALE, _ = _evaluate_on_tests(
                    model_gs.best_estimator_, tests_bin, tests_no_bin, false_alarm_penalty)

                fold_results[(name, win_size)] = {'MAE': y_error_MAE, 'MALE': y_error_MALE}

        all_folds.append(fold_results)

    # Aggregate
    summary_rows = []
    all_keys = set()
    for fold in all_folds:
        all_keys.update(fold.keys())

    for (model_name, win_size) in sorted(all_keys):
        mae_means = [float(np.mean(f[(model_name, win_size)]['MAE']))
                     for f in all_folds if (model_name, win_size) in f]
        male_means = [float(np.mean(f[(model_name, win_size)]['MALE']))
                      for f in all_folds if (model_name, win_size) in f]
        summary_rows.append({
            'model': model_name, 'win_size': win_size,
            'mean_MAE': float(np.mean(mae_means)), 'std_MAE': float(np.std(mae_means)),
            'mean_MALE': float(np.mean(male_means)), 'std_MALE': float(np.std(male_means)),
            'n_folds': len(mae_means),
        })

    return {
        'per_fold': all_folds,
        'summary': pd.DataFrame(summary_rows),
        'n_tanks': n_tanks,
    }
