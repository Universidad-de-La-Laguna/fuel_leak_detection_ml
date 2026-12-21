"""Type definitions for the fuel_leak_detection_ml library."""

from __future__ import annotations

from typing import Any, Callable, TypedDict, Union

import numpy as np
import numpy.typing as npt
from sklearn.compose import ColumnTransformer


class TankData(TypedDict):
    """Daily inventory data for a single tank."""
    start: list[float]   # Opening stock level per day (litres)
    final: list[float]   # Closing stock level per day (litres)
    sales: list[float]   # Daily sales volume (litres)
    theor: list[float]   # Theoretical stock level per day (litres)
    varia: list[float]   # Variation: final - theoretical (litres)


class Sequence(TypedDict):
    """A single temporal sequence (42 days) with leak metadata."""
    tank_id: int                # Source tank index within generation input
    leakstart: int              # Day index when leak begins
    leaksize: float             # Leak volume per day (0 for normal)
    offset: int                 # Position in original tank data
    leaks: list[float]          # Leak volume per day (0 for no-leak days)
    start: list[float]          # Opening stock per day
    final: list[float]          # Closing stock per day
    sales: list[float]          # Sales per day
    theor: list[float]          # Theoretical stock per day
    varia: list[float]          # Variation per day


class SequenceFile(TypedDict):
    """Contents of a sequence pickle file."""
    normal: list[Sequence]      # Sequences without leaks
    constant: list[Sequence]    # Sequences with constant volume leaks
    variable: list[Sequence]    # Sequences with variable volume leaks


class Window(TypedDict):
    """A sliding window extracted from a sequence."""
    start: list[float]
    final: list[float]
    sales: list[float]
    theor: list[float]
    varia: list[float]


class ModelSpec(TypedDict):
    """Specification for a single ML model with its hyperparameter grid."""
    model: type                 # sklearn classifier class
    grid: dict[str, Any] | list[dict[str, Any]]  # GridSearchCV parameter grid


class ModelInfo(TypedDict):
    """Metadata stored alongside a saved model."""
    best_params: dict[str, Any]
    best_score: float
    error_rates: dict[str, list[float]]
    data: dict[str, Any]


class ExperimentSpec(TypedDict):
    """Specification for a visualization experiment."""
    feature: str                # Feature name for display
    leak: str                   # Leak type for display
    exp_numbers: list[str]      # Experiment directory numbers


class Forecast(TypedDict):
    """Prediction results for a single test sequence."""
    y_test_probs: list[list[float]]
    y_test_pred: list[int]


# Type aliases for complex return types.
# NOTE: these assignments execute at import time (they are not annotations
# deferred by `from __future__ import annotations`), so they must use
# typing.Union instead of the PEP 604 `X | Y` syntax to keep the package
# importable on Python 3.9.
FeatureVector = Union[list[float], float]
CharacteristicFunc = Callable[[Window], FeatureVector]

#: Test sample: tuple of (X features array, y labels list)
TestSample = tuple[npt.NDArray[np.float64], list[Union[int, float]]]

#: Full split data for a single window size
SplitData = tuple[
    npt.NDArray[np.float64],    # X_train
    list[int],                   # y_train
    npt.NDArray[np.int64],       # groups (sequence origin IDs for GroupKFold)
    ColumnTransformer,           # identity column adapter (v1.1; raw features)
    list[TestSample],            # train_bin
    list[TestSample],            # train_no_bin
    list[TestSample],            # tests_bin
    list[TestSample],            # tests_no_bin
]
