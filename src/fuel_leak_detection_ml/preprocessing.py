"""Data preprocessing for tank inventory data.

Provides missing-value imputation and outlier detection over the daily
inventory series, applied before sequence generation and training.
"""

from __future__ import annotations

import copy
import logging
from typing import Literal

import numpy as np
import pandas as pd

from .types import TankData

logger = logging.getLogger(__name__)

TANK_KEYS = ['start', 'final', 'sales', 'theor', 'varia']


def impute_missing_values(
    tanks: list[TankData],
    method: Literal['linear', 'forward', 'drop'] = 'linear',
) -> list[TankData]:
    """Impute missing (NaN) values in tank inventory data.

    :param tanks: List of tank dictionaries.
    :param method: Imputation strategy:

        - ``'linear'``: Linear interpolation for gaps (default).
        - ``'forward'``: Forward fill (last valid observation carried forward).
        - ``'drop'``: Remove days with any NaN (shortens the series).

    :return: New list of tank dictionaries with NaN values handled.
        Original data is not modified.
    :raises ValueError: If ``method`` is not one of 'linear', 'forward', 'drop'.
    """
    result = []
    for i, tank in enumerate(tanks):
        df = pd.DataFrame({k: tank[k] for k in TANK_KEYS})
        n_nan = int(df.isna().sum().sum())
        if n_nan == 0:
            result.append(copy.deepcopy(tank))
            continue

        logger.info('Tank %d: imputing %d NaN values using method=%s', i, n_nan, method)
        if method == 'linear':
            df = df.interpolate(method='linear', limit_direction='both')
        elif method == 'forward':
            df = df.ffill().bfill()
        elif method == 'drop':
            df = df.dropna().reset_index(drop=True)
        else:
            raise ValueError(f"Unknown imputation method '{method}'. Use 'linear', 'forward', or 'drop'.")

        result.append({k: df[k].tolist() for k in TANK_KEYS})
    return result


def detect_outliers(
    tanks: list[TankData],
    column: str = 'varia',
    method: Literal['zscore', 'iqr', 'mad'] = 'zscore',
    threshold: float = 3.0,
) -> pd.DataFrame:
    """Detect outlier days in tank data.

    :param tanks: List of tank dictionaries.
    :param column: Which variable to check for outliers.
    :param method: Detection method:

        - ``'zscore'``: Flag values where |z-score| > threshold (default).
        - ``'iqr'``: Flag values outside [Q1 - threshold*IQR, Q3 + threshold*IQR].
        - ``'mad'``: Modified z-score using Median Absolute Deviation (robust).

    :param threshold: Sensitivity threshold (default 3.0).
    :return: DataFrame with columns: tank_id, day, value, method, threshold.
    :raises ValueError: If ``method`` is not one of 'zscore', 'iqr', 'mad'.
    """
    rows = []
    for i, tank in enumerate(tanks):
        vals = np.array(tank[column], dtype=float)
        clean = vals[~np.isnan(vals)]
        if len(clean) < 2:
            continue

        if method == 'zscore':
            mean, std = np.mean(clean), np.std(clean)
            if std > 0:
                mask = np.abs(vals - mean) / std > threshold
            else:
                mask = np.zeros(len(vals), dtype=bool)
        elif method == 'iqr':
            q1, q3 = np.percentile(clean, [25, 75])
            iqr = q3 - q1
            lower = q1 - threshold * iqr
            upper = q3 + threshold * iqr
            mask = (vals < lower) | (vals > upper)
        elif method == 'mad':
            median = np.median(clean)
            mad = np.median(np.abs(clean - median))
            if mad > 0:
                modified_z = 0.6745 * (vals - median) / mad
                mask = np.abs(modified_z) > threshold
            else:
                mask = np.zeros(len(vals), dtype=bool)
        else:
            raise ValueError(f"Unknown method '{method}'. Use 'zscore', 'iqr', or 'mad'.")

        outlier_days = np.where(mask)[0]
        for day in outlier_days:
            rows.append({
                'tank_id': i,
                'day': int(day),
                'value': float(vals[day]),
                'method': method,
                'threshold': threshold,
            })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=['tank_id', 'day', 'value', 'method', 'threshold'])
