"""Model persistence for the training pipeline.

Saves and loads trained models, their metadata, and experiment parameters to
and from disk, and consolidates saved results into analysis-ready DataFrames.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
from importlib.metadata import version
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import GridSearchCV

from .types import ModelInfo


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that handles numpy arrays by converting them to lists."""

    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return json.JSONEncoder.default(self, obj)


def _dump_parameters(
    result_path: str,
    input_file_name: str,
    leak_name: str,
    char_name: str,
    param: dict[str, Any],
) -> None:
    """Save training parameters to a JSON file.

    :param result_path: Directory to save to
    :param input_file_name: Name of the input sequence file
    :param leak_name: Leak type name
    :param char_name: Characteristic/feature name
    :param param: Dictionary of additional parameters (not modified)
    """
    training_param = dict(param)  # shallow copy: do not mutate the caller's dict
    training_param['input_file_name'] = input_file_name
    if input_file_name and os.path.isfile(input_file_name):
        with open(input_file_name, 'rb') as source:
            training_param['input_sha256'] = hashlib.sha256(source.read()).hexdigest()
    training_param['python'] = platform.python_version()
    training_param['dependencies'] = {name: version(name) for name in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'joblib')}
    from . import __version__  # lazy: avoids a circular import at package load
    training_param['software_version'] = __version__
    training_param['leak_name'] = leak_name
    training_param['char_name'] = char_name
    def _default_serializer(o):
        return f"<<non-serializable: {type(o).__qualname__}>>"

    with open(os.path.join(result_path, 'parameters.json'), 'w') as fp:
        json.dump(training_param, fp, default=_default_serializer)


def _dump_model(
    result_path: str,
    model_gs: GridSearchCV,
    win_size: int,
    model_name: str,
    error_rates: dict[str, list[float]],
    data: dict[str, Any],
) -> None:
    """Save a trained model and its metadata to files.

    :param result_path: Directory to save to
    :param model_gs: Fitted GridSearchCV object
    :param win_size: Window size used
    :param model_name: Name of the model
    :param error_rates: Dictionary with 'error_MAE' and 'error_MALE' lists
    :param data: Dictionary with test data and forecasts
    """
    dump_name = f'{model_name}_{win_size}'
    joblib.dump(model_gs.best_estimator_, os.path.join(result_path, f'{dump_name}_model.joblib'))
    model_info: ModelInfo = {
        'best_params': {k.removeprefix('model__'): v for k, v in model_gs.best_params_.items()},
        'best_score': model_gs.best_score_,
        'error_rates': error_rates,
        'data': data,
    }
    with open(os.path.join(result_path, f'{dump_name}_model_info.json'), 'w') as fp:
        json.dump(model_info, fp, cls=NumpyEncoder)


def _load_model(
    result_path: str,
    win_size: int,
    model_name: str,
) -> tuple[Any, ModelInfo]:
    """Load a trained model and its metadata from files.

    :param result_path: Directory to load from
    :param win_size: Window size of the model
    :param model_name: Name of the model
    :return: Tuple of (model, model_info_dict)
    """
    dump_name = f'{model_name}_{win_size}'
    model = joblib.load(os.path.join(result_path, f'{dump_name}_model.joblib'))
    with open(os.path.join(result_path, f'{dump_name}_model_info.json'), 'r') as fp:
        model_info = json.load(fp)
    return model, model_info


def load_experiment_results(experiment_path: str) -> pd.DataFrame:
    """Load all model results from an experiment directory into a DataFrame.

    Reads every ``*_model_info.json`` file in the given directory and
    returns a consolidated table suitable for analysis and plotting.

    :param experiment_path: Path to an experiment directory (e.g., ``results/experiment_1``).
    :return: DataFrame with columns:

        - ``model``: model name
        - ``win_size``: window size
        - ``best_score``: best cross-validated score
        - ``mean_MAE``: mean per-sequence MAE
        - ``mean_MALE``: mean per-sequence MALE
        - ``best_params``: best hyperparameters (as a string)

    Example::

        from fuel_leak_detection_ml.persistence import load_experiment_results

        df = load_experiment_results('results/experiment_1')
        print(df.sort_values('mean_MAE'))
    """
    import glob

    rows = []
    for info_file in sorted(glob.glob(os.path.join(experiment_path, '*_model_info.json'))):
        basename = os.path.basename(info_file)
        parts = basename.replace('_model_info.json', '').rsplit('_', 1)
        if len(parts) != 2:
            continue
        model_name, win_size_str = parts
        try:
            win_size = int(win_size_str)
        except ValueError:
            continue
        with open(info_file, 'r') as fp:
            info = json.load(fp)
        rows.append({
            'model': model_name,
            'win_size': win_size,
            'best_score': info.get('best_score', float('nan')),
            'mean_MAE': float(np.mean(info.get('error_rates', {}).get('error_MAE', []))),
            'mean_MALE': float(np.mean(info.get('error_rates', {}).get('error_MALE', []))),
            'best_params': str(info.get('best_params', {})),
        })

    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=['model', 'win_size', 'best_score', 'mean_MAE', 'mean_MALE', 'best_params'])


def _create_result_subdir(
    project_root_dir: str,
    result_subdir: str = 'experiment_',
) -> str:
    """Create a new numbered result subdirectory.

    :param project_root_dir: Parent directory for results
    :param result_subdir: Prefix for subdirectory names
    :return: Path of the created directory
    """
    counter = 1
    while True:
        result_path = os.path.join(project_root_dir, result_subdir + str(counter))
        try:
            # exist_ok=False makes creation atomic: if a concurrent process
            # claims the same number first, retry with the next one instead
            # of silently sharing (and overwriting) its directory.
            os.makedirs(result_path, exist_ok=False)
        except FileExistsError:
            counter += 1
            continue
        return result_path


def load_model(experiment_path: str, win_size: int, model_name: str) -> tuple[Any, ModelInfo]:
    """Load a trusted v1.1 pipeline and metadata for prediction on raw features.

    Only load trusted local joblib artifacts. Use the same characteristic and
    window size as training; scaling is already part of the returned pipeline.
    Legacy estimator-only artifacts must be retrained.
    """
    model, info = _load_model(experiment_path, win_size, model_name)
    if info['data'].get('feature_space') != 'raw':
        raise ValueError('Legacy model lacks a complete pipeline; retrain with version 1.1 or later')
    return model, info
