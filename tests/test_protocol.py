"""Tests of the evaluation protocol: splits, fold-local scaling, persistence and loading."""
import importlib
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from fuel_leak_detection_ml import make_seq_file, train_test_models, train_test_splits
from fuel_leak_detection_ml.persistence import _load_model

FAST = {'NB': {'model': GaussianNB, 'grid': {}}}


def test_split_does_not_depend_on_window_list(seq_file_path):
    a = train_test_splits(seq_file_path, 'constant', 'variation', [5, 14], random_state=42)[14]
    b = train_test_splits(seq_file_path, 'constant', 'variation', [14], random_state=42)[14]
    np.testing.assert_array_equal(a[0], b[0])
    for (x, y), (xx, yy) in zip(a[6], b[6]):
        np.testing.assert_array_equal(x, xx)
        assert y == yy


def test_cv_scaler_only_fits_fold_training_rows(seq_file_path, monkeypatch):
    rows = []
    original = StandardScaler.fit
    def spy(self, X, *args, **kwargs):
        rows.append(len(X))
        return original(self, X, *args, **kwargs)
    monkeypatch.setattr(StandardScaler, 'fit', spy)
    splits = train_test_splits(seq_file_path, 'constant', 'variation', [5], random_state=42)
    assert rows == [], 'Split creation fitted a scaler before cross-validation'
    train_test_models(FAST, splits, random_state=42)
    assert any(n < len(splits[5][0]) for n in rows), 'No fold-local scaler fit occurred'


def test_saved_pipeline_and_cli_exact_roundtrip(seq_file_path, tmp_path):
    splits = train_test_splits(seq_file_path, 'constant', 'variation', [5, 14], random_state=42)
    result = train_test_models(FAST, splits, output_path=str(tmp_path),
                              input_file_name=seq_file_path, leak_name='constant', char_name='variation',
                              random_state=42, false_alarm_penalty=37.0)
    folder = tmp_path / 'experiment_1'
    model, info = _load_model(str(folder), 14, 'NB')
    assert isinstance(model, Pipeline)
    actual = subprocess.run([sys.executable, '-B', '-m', 'fuel_leak_detection_ml.cli', 'evaluate',
                             '--model-path', str(folder), '--model-name', 'NB', '--win-size', '14'],
                            capture_output=True, text=True, check=True, env=os.environ.copy())
    metrics = json.loads(actual.stdout)
    assert metrics['error_MALE'] == result[14]['NB']['error_MALE']
    assert metrics['error_MAE'] == result[14]['NB']['error_MAE']
    for new, old in zip(metrics['forecasts'], info['data']['y_tests_forecasts']):
        assert new['y_test_pred'] == old['y_test_pred']
        np.testing.assert_allclose(new['y_test_probs'], old['y_test_probs'], rtol=1e-12, atol=1e-14)
    params = json.loads((folder / 'parameters.json').read_text())
    assert params['false_alarm_penalty'] == 37.0
    assert params['random_state'] == 42
    assert len(params['input_sha256']) == 64
    np.testing.assert_array_equal(model.predict(splits[14][6][0][0]),
                                  metrics['forecasts'][0]['y_test_pred'])


def test_loto_preserves_twin_groups(synthetic_tanks, monkeypatch):
    training = importlib.import_module('fuel_leak_detection_ml.training')
    evaluation = importlib.import_module('fuel_leak_detection_ml.evaluation')
    original = training._make_training_set
    calls = []
    def spy(sequences, *args, **kwargs):
        n = len(sequences) // 2
        ids = kwargs.get('group_ids')
        assert ids is not None, 'LOTO does not pass shared twin IDs'
        assert ids[:n] == ids[n:]
        calls.append(n)
        return original(sequences, *args, **kwargs)
    monkeypatch.setattr(training, '_make_training_set', spy)
    tanks = [{k: v[:70] for k, v in t.items()} for t in synthetic_tanks]
    evaluation.leave_one_tank_out(tanks, 'constant', 'variation', FAST, win_sizes=[5], random_state=42)
    assert calls == [3, 3]


@pytest.mark.parametrize('feature,win,match', [('diff_variation', 1, 'win_size'),
                                              ('filtered_agr_var', 14, 'first_day')])
def test_invalid_features_fail_clearly(seq_file_path, feature, win, match):
    with pytest.raises(ValueError, match=match):
        train_test_splits(seq_file_path, 'constant', feature, [win], random_state=42)


def _csv(tmp_path, station, dates):
    p = tmp_path / (station + '.csv')
    frame = pd.DataFrame({'station': station, 'Tanque': '1', 'Carburante': 'diesel',
                          'date': dates, 'start': 1000., 'final': 900., 'sales': 100.,
                          'theor': 900., 'varia': 0.})
    frame.to_csv(p, index=False)
    return str(p)


def test_loader_keeps_stations_apart(tmp_path):
    from fuel_leak_detection_ml import get_file_data
    dates = pd.date_range('2020-01-01', periods=45).astype(str)
    files = [_csv(tmp_path, s, dates) for s in ['A', 'B']]
    mapping = {k: k for k in ['start', 'final', 'sales', 'theor', 'varia']}
    tanks = get_file_data(files, column_map=mapping, station_column='station', date_column='date')
    assert len(tanks) == 2
    assert all(len(t['start']) == 45 for t in tanks)


@pytest.mark.parametrize('dates', [['2020-01-01', '2020-01-03'], ['2020-01-01', '2020-01-01']])
def test_loader_rejects_gaps_and_duplicates(tmp_path, dates):
    from fuel_leak_detection_ml import get_file_data
    file = _csv(tmp_path, 'A', dates)
    with pytest.raises(ValueError, match='consecutive|duplicate'):
        get_file_data([file], column_map={k: k for k in ['start','final','sales','theor','varia']},
                      date_column='date')


def test_sequences_reject_nonfinite(synthetic_tanks, tmp_path):
    synthetic_tanks[0]['varia'][4] = float('nan')
    with pytest.raises(ValueError, match='finite'):
        make_seq_file(synthetic_tanks, str(tmp_path / 'x.pkl'))


def test_tank_split_has_no_shared_tanks_or_inner_groups(synthetic_tanks, tmp_path):
    tanks = synthetic_tanks + [{k: list(v) for k, v in synthetic_tanks[0].items()}]
    path = str(tmp_path / 'tanks.pkl')
    make_seq_file(tanks, path, random_state=42)
    split = train_test_splits(path, 'constant', 'variation', [5], random_state=42, split_by='tank')[5]
    metadata = split[3].split_metadata_
    train = {s['tank_id'] for s in metadata['train_sources']}
    test = {s['tank_id'] for s in metadata['test_sources']}
    assert not train & test
    assert set(split[2]) == train
    assert len(train) == 2 and len(test) == 1
