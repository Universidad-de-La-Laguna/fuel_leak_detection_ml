"""Feature extraction (characteristic) functions for the ML pipeline.

Each characteristic function takes a window dictionary with keys
'start', 'final', 'sales', 'theor', 'varia' and returns a feature vector.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.stats

from .types import CharacteristicFunc, Window


def _agr_variation(window: Window) -> float:
    """Aggregated variation.

    :param window: Window dictionary with station data
    :return: Aggregated variation of the sequence (scalar)
    """
    return sum(window['varia'])


def _variation(window: Window) -> list[float]:
    """Variation.

    :param window: Window dictionary with station data
    :return: List of variation values of the sequence
    """
    return list(window['varia'])


def _sales_variation(window: Window) -> list[float]:
    """Sales and Variation concatenated.

    :param window: Window dictionary with station data
    :return: List of sale and variation values of the sequence
    """
    return list(window['sales']) + list(window['varia'])


def _var_over_sales(window: Window) -> list[float]:
    """Variation over Sales ratio.

    Computes ``variation / abs(sales)`` for each day, normalising the variation
    signal by the daily activity level. Uses ``max(1, abs(sales))`` as the
    divisor, so the feature is well defined regardless of the sign convention
    used for sales. When sales are zero or very small, the divisor is floored
    to 1 to avoid division by zero.

    :param window: Window dictionary with station data.
    :return: List of variation-over-sales values (one per day in the window).
    """
    return [var / max(1, abs(sal)) for var, sal in zip(window['varia'], window['sales'])]


def _filtered_agr_variation(
    window: Window,
    first_day: int,
    last_day: int | None = None,
    filter_wide: int = 3,
    sel_feat: list[str] | None = None,
) -> list[float]:
    """Filtered Aggregated Variation.

    Applies statistical filtering with outlier removal, rolling mean,
    and probability estimation using a normal distribution.

    :param window: Window dictionary with station data
    :param first_day: First day of the sequence
    :param last_day: Last day of the sequence
    :param filter_wide: Width of the rolling mean filter
    :param sel_feat: List of feature names to select from the result
    :return: List of selected feature values
    """
    if sel_feat is None:
        sel_feat = ['acc', 'acc_ld', 'Prob']

    if not 1 <= first_day < len(window['varia']):
        raise ValueError('filtered_agr_var requires 1 <= first_day < win_size; use make_filtered_agr_variation(first_day=...)')
    df = pd.DataFrame.from_dict(window)
    val_cols = 'varia'
    leak_days = len(df) - first_day if last_day is None else last_day - first_day
    no_leak_days = first_day

    if no_leak_days <= leak_days:
        raise ValueError(
            f"Window too short for filtered_agr_variation: first_day={first_day}, "
            f"window_length={len(df)}, requires first_day > window_length/2"
        )
    df_nld = df[0:first_day].copy(deep=True)
    mean = df_nld[val_cols].mean()
    std = df_nld[val_cols].std()
    outlier_idx = np.abs(df_nld[val_cols] - mean) > std
    df_nld['out_filt'] = np.where(outlier_idx, mean, df_nld[val_cols])

    df_nld['filtered'] = df_nld['out_filt'].rolling(filter_wide, min_periods=1).mean()
    df_nld['acc_t'] = df_nld['filtered'].rolling(leak_days).sum()
    df_nld = df_nld.dropna()
    df_nld['acc'] = df_nld['acc_t'].rolling(no_leak_days - leak_days + 1).mean()
    df_nld['acc_std'] = df_nld['acc_t'].rolling(no_leak_days - leak_days + 1).std()
    acc_ld = df[no_leak_days: no_leak_days + leak_days][val_cols].sum()
    df_nld['acc_ld'] = float(acc_ld)

    df_nld = df_nld.dropna()
    df_nld['Prob'] = scipy.stats.norm(df_nld['acc'], df_nld['acc_std']).pdf(df_nld['acc_ld'])

    return list(df_nld[sel_feat].iloc[0])


def make_filtered_agr_variation(
    first_day: int = 28,
    filter_wide: int = 3,
    sel_feat: list[str] | None = None,
) -> CharacteristicFunc:
    """Create a filtered aggregated variation characteristic with bound parameters.

    The underlying function requires a split point (``first_day``) that divides
    the window into a reference portion (days ``0..first_day-1``) and a test
    portion (days ``first_day..end``). This factory binds that parameter so
    the returned callable conforms to the standard characteristic protocol.

    .. note::
        This characteristic requires ``win_size >= first_day + 2`` to
        produce meaningful statistics. Using small windows with the default
        ``first_day=28`` requires adjusting the parameter accordingly.

    :param first_day: Index that splits reference vs test days in the window.
        Default is 28 (suitable for full 42-day sequences used as windows).
    :param filter_wide: Width of the rolling mean filter.
    :param sel_feat: Feature names to extract. Default: ``['acc', 'acc_ld', 'Prob']``.
    :return: A characteristic function compatible with the training pipeline.

    Example::

        from fuel_leak_detection_ml.features import make_filtered_agr_variation, register_characteristic
        # For win_size=14, use first_day=10 (10 reference + 4 test days)
        char_fn = make_filtered_agr_variation(first_day=10)
        register_characteristic('filtered_agr_var_w14', char_fn)
    """
    def _bound(window: Window) -> list[float]:
        return _filtered_agr_variation(window, first_day, filter_wide=filter_wide, sel_feat=sel_feat)
    return _bound


def _window_statistics(window: Window) -> list[float]:
    """Statistical summary of the variation within the window.

    Computes mean, std, min, max, range, skewness, number of sign changes,
    and linear trend slope of the ``varia`` column.

    :param window: Window dictionary with station data.
    :return: List of 8 statistical features.
    """
    v = np.array(window['varia'], dtype=float)
    mean = float(np.mean(v))
    std = float(np.std(v)) if len(v) > 1 else 0.0
    vmin = float(np.min(v))
    vmax = float(np.max(v))
    vrange = vmax - vmin
    # Skewness (Fisher definition, 0 for <3 samples)
    if len(v) >= 3 and std > 0:
        skew = float(scipy.stats.skew(v))
    else:
        skew = 0.0
    # Sign changes
    signs = np.sign(v)
    sign_changes = int(np.sum(signs[1:] != signs[:-1])) if len(v) > 1 else 0
    # Linear trend (slope of linear regression on index)
    if len(v) >= 2:
        x = np.arange(len(v))
        slope = float(np.polyfit(x, v, 1)[0])
    else:
        slope = 0.0
    return [mean, std, vmin, vmax, vrange, skew, float(sign_changes), slope]


def _diff_variation(window: Window) -> list[float]:
    """First difference of the variation series within the window.

    Captures changes in the rate of variation. A sudden drop in the
    first difference may indicate the onset of a leak.

    :param window: Window dictionary with station data.
    :return: List of (win_size - 1) difference values.
    """
    v = window['varia']
    if len(v) < 2:
        raise ValueError('diff_variation requires win_size >= 2')
    return [v[i] - v[i - 1] for i in range(1, len(v))]


def _cumulative_variation(window: Window) -> list[float]:
    """Cumulative sum of variation within the window.

    A steadily decreasing cumulative sum is a strong indicator of an
    ongoing fuel leak, as each day adds a negative contribution.

    :param window: Window dictionary with station data.
    :return: List of cumulative sums (same length as window).
    """
    v = window['varia']
    cumsum = 0.0
    result = []
    for val in v:
        cumsum += val
        result.append(cumsum)
    return result


characteristics: dict[str, CharacteristicFunc] = {
    'variation': _variation,
    'agr_variation': _agr_variation,
    'sales_variation': _sales_variation,
    'var_over_sales': _var_over_sales,
    'filtered_agr_var': make_filtered_agr_variation(first_day=28),
    'window_statistics': _window_statistics,
    'diff_variation': _diff_variation,
    'cumulative_variation': _cumulative_variation,
}


def register_characteristic(name: str, func: CharacteristicFunc, overwrite: bool = False) -> None:
    """Register a custom characteristic function for use in the training pipeline.

    Example::

        from fuel_leak_detection_ml import register_characteristic

        def my_feature(window):
            return [v * s for v, s in zip(window['varia'], window['sales'])]

        register_characteristic('varia_times_sales', my_feature)

    :param name: Name to register the function under (used as char_name in training).
    :param func: Callable that takes a Window dict and returns a feature vector.
    :param overwrite: If True, silently replace an existing registration. Default False.
    :raises ValueError: If name is already registered and overwrite is False.
    """
    if name in characteristics and not overwrite:
        raise ValueError(f"Characteristic '{name}' is already registered. Use overwrite=True to replace.")
    characteristics[name] = func
