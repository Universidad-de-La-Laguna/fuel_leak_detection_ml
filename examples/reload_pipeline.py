"""Complete synthetic CSV-to-pipeline example; outputs go to a fresh temp folder."""
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.naive_bayes import GaussianNB

from fuel_leak_detection_ml import (
    get_file_data, load_model, make_seq_file, test_model,
    train_test_models, train_test_splits,
)

root = Path(tempfile.mkdtemp(prefix='leaksense_reload_'))
rng = np.random.RandomState(42)
frames = []
for tank_id in range(3):
    days = 100
    sales = rng.uniform(100, 300, days)
    start = np.full(days, 12000.0)
    variation = rng.normal(0, 15, days)
    frames.append(pd.DataFrame({
        'station': 'synthetic', 'tank': tank_id, 'fuel': 'diesel',
        'date': pd.date_range('2020-01-01', periods=days),
        'start': start, 'sales': sales, 'theor': start - sales,
        'final': start - sales + variation, 'varia': variation,
    }))
source = root / 'synthetic.csv'
pd.concat(frames).to_csv(source, index=False)
tanks = get_file_data(
    [str(source)], tank_column='tank', fuel_column='fuel',
    station_column='station', date_column='date',
    column_map={k: k for k in ['start', 'final', 'sales', 'theor', 'varia']})
sequences = str(root / 'sequences.pkl')
make_seq_file(tanks, sequences, random_state=42)
splits = train_test_splits(sequences, 'constant', 'variation',
                           win_sizes=[5, 14], random_state=42, split_by='tank')
results = train_test_models(
    {'NB': {'model': GaussianNB, 'grid': {}}}, splits,
    output_path=str(root / 'results'), input_file_name=sequences,
    leak_name='constant', char_name='variation', random_state=42,
    false_alarm_penalty=282.8)
experiment = str(root / 'results' / 'experiment_1')
reloaded = test_model(experiment, 14, 'NB')
assert reloaded['error_MAE'] == results[14]['NB']['error_MAE']
assert reloaded['error_MALE'] == results[14]['NB']['error_MALE']
pipeline, metadata = load_model(experiment, 14, 'NB')
# Raw variation features; scaling is already part of the saved pipeline.
raw_window = np.asarray(tanks[0]['varia'][:14]).reshape(1, -1)
assert pipeline.predict(raw_window).shape == (1,)
for (X, _), old in zip(splits[14][6], metadata['data']['y_tests_forecasts']):
    np.testing.assert_array_equal(pipeline.predict(X), old['y_test_pred'])
print(json.dumps({'experiment': experiment, 'mean_MAE': reloaded['mean_MAE'],
                  'mean_MALE': reloaded['mean_MALE'], 'roundtrip': 'passed'}, indent=2))
