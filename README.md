# LeakSense — Fuel Leak Detection ML Library

[![CI](https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)

**LeakSense** (`fuel_leak_detection_ml`, version 1.1.0) is a Python library for
inventory-based fuel-leak classification experiments in underground storage
tanks, following the research configuration derived from the European standard
**UNE-EN 13160-5:2017** (42-day records, leak of 0.8 L/h = 19.2 L/day injected
from day 28, 14-day detection interval). It packages the methodology of three
prior studies by the authors (Sigut et al. 2014; Alayón et al. 2020; Toledo et
al. 2024) into a tested, documented, reusable tool.

It is research software: the examples do not establish regulatory certification
or field performance. An amended edition, UNE-EN 13160-5:2017+A1:2025, exists;
conformity with that amendment has not been assessed.

## Architecture

```
                    Excel/CSV files (station, tank, date columns)
                         |
                    get_file_data()         identity + consecutive-date validation
                         |
                  impute_missing_values()   [optional]
                         |
                    make_seq_file()  ───────────> sequences.pkl (tank_id, offset)
                         |
                  train_test_splits()       split_by='pair' | 'tank'; raw features
                    /          \
          train_test_models()   EDA tools
          /    |    |    \      (summary_statistics, compute_separability_metrics,
         NB   LR  SVM   RF     plot_feature_pca, plot_feature_scatter, ...)
         DT  KNN  MLP  GB  HGB  + ThresholdDetector baseline
                    |           Pipeline(StandardScaler, model) fitted inside grouped CV
                    \
            test_model() / load_model()     archived test set, fitted pipeline
            compute_sequence_detection_rate(), compute_detection_delay()
            bootstrap_ci() / compare_models() / compare_all_models()
            plot_confusion_matrices(), results_to_latex()
```

## Capabilities

- Paired normal, constant-leak and variable-leak 42-day sequences from daily inventory.
- Eight feature extractors (custom ones via `register_characteristic()`), nine
  grid-searched classifiers and a fitted threshold reference rule.
- Fold-local scaling inside a scikit-learn `Pipeline`; twin sequences share CV
  groups; optional tank-disjoint model selection and holdout (`split_by='tank'`)
  and `leave_one_tank_out()`.
- Window metrics (MAE, cost-weighted MALE), sequence detection rate, false
  alarms, detection delay, `compliance_days`, bootstrap CIs, Wilcoxon/Friedman
  tests with Holm correction, 11 plot types and LaTeX export.
- Experiments persist the fitted pipeline, raw test features, labels, forecasts,
  penalty, seed, input checksum and dependency versions; `test_model()` and the
  CLI reevaluate the archived test set exactly.

## Installation

From source (current):

```bash
git clone https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml.git
cd fuel_leak_detection_ml
pip install .
```

From PyPI (once released): `pip install fuel-leak-detection-ml`

For the exact article environment use Python 3.12 and install
`requirements-reproduction.txt` first (see *Reproduce the article*).

## Quick start

Run the complete, self-contained example — synthetic CSV inventory with station
IDs and dates, tank-disjoint training, save and exact reload:

```bash
python examples/reload_pipeline.py
```

Or step by step:

```python
from sklearn.naive_bayes import GaussianNB
from fuel_leak_detection_ml import (get_file_data, make_seq_file,
    train_test_splits, train_test_models, test_model, load_model,
    model_data, ThresholdDetector)

# 1. Load daily inventory (start/final/sales/theor/varia) with identity checks
tanks = get_file_data(['station_A.xlsx'], station_column='station',
                      date_column='date')

# 2. Build 42-day sequences: leak-free + constant/variable leaks from day 28
make_seq_file(tanks, 'sequences.pkl', random_state=42)

# 3. Raw 'variation' features for window sizes 5 and 14, whole tanks held out
splits = train_test_splits('sequences.pkl', 'constant', 'variation',
                           win_sizes=[5, 14], random_state=42, split_by='tank')

# 4. Grid-search the 9 default classifiers + the threshold baseline
models = {**model_data,
          'Threshold Baseline': {'model': ThresholdDetector, 'grid': {}}}
results = train_test_models(models, splits, output_path='results',
                            input_file_name='sequences.pkl',
                            leak_name='constant', char_name='variation',
                            random_state=42, false_alarm_penalty=282.8)

# 5. Exact reevaluation of the archived test set, or prediction on new windows
metrics = test_model('results/experiment_1', 14, 'Random Forest')
pipeline, info = load_model('results/experiment_1', 14, 'Random Forest')
```

Each call with `output_path` creates a new numbered `experiment_N/`. Only load
trusted joblib/pickle artifacts. Models and splits from version 1.0.x use a
different feature-space contract: see [MIGRATION.md](MIGRATION.md).

## Input contract

Each tank has equally long numeric arrays `start`, `final`, `sales`, `theor`,
`varia` in litres, one ordered record per consecutive day. Use `station_column`
and `date_column` when loading CSV/Excel: dates are sorted and duplicates or
gaps rejected; repeated tank IDs across files require station IDs or an explicit
`assume_same_tanks=True`. Without dates, continuity is the caller's
responsibility. Impute missing values before sequence generation; dropping an
interior day breaks the daily protocol. `get_file_data()` reads the second sheet
of an Excel workbook by default and expects the Spanish column names of
`DEFAULT_COLUMN_MAP`; pass `column_map` and `sheet_index` for other layouts.

## CLI

```bash
fuel-leak-detect generate --input inventory.xlsx --output sequences.pkl --seed 42
fuel-leak-detect train --sequences sequences.pkl --leak constant --feature variation \
                       --output results --win-sizes 5,14 --seed 42
fuel-leak-detect evaluate --model-path results/experiment_1 \
                          --model-name "Naive Bayes" --win-size 14
```

`evaluate` prints JSON metrics for the archived test set with the original
penalty; it never rebuilds a split. CLI training uses the paired-sequence split;
use the Python API for tank holdout and custom station/date columns.

## Evaluation limits

The default pair split keeps twins together but other offsets of the same tank
may share raw days; use `split_by='tank'` (at least three tanks) or
`leave_one_tank_out()` for tank-disjoint evaluation. Tank separation is not
station separation. MALE is a mean equivalent cost per window that combines
missed daily leak volume with a configurable false-alarm penalty; fix the
penalty when comparing different test sets. `compliance_days` and
`train_accepted` are research diagnostics, not certificates. Statistical helpers
need independent sampling units: overlapping windows and repeated random splits
of the same records are not independent datasets. `diff_variation` needs a
window of at least 2; bind `make_filtered_agr_variation(first_day=...)` for
short windows. Convergence warnings are kept visible.

## Reproduce the article

```bash
python -m pip install -r requirements-reproduction.txt
python -m pip install .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper/make_article_figures.py
```

See [paper/README.md](paper/README.md). The JSON output records seed, partition,
penalty, dependency versions and per-sequence metrics; the source distribution
ships the script and the expected results, the wheel installs the library only.

## Tests and documentation

```bash
python -m pip install '.[dev,docs]'
python -m pytest                       # 300 tests
python -m sphinx -b html docs docs/_build/html
```

Set `LEAKSENSE_DOCS_OFFLINE=1` for an offline manual build. The API targets
Python 3.9+; CI runs the suite on Linux (3.9–3.12) and an install smoke test on
Windows and macOS.

## Project structure

```
fuel_leak_detection_ml/
├── src/fuel_leak_detection_ml/   # 13 modules: data_loading, preprocessing, sequences,
│                                 #   features, training, evaluation, baseline, models,
│                                 #   persistence, visualization, eda, types, cli
├── tests/                        # 300 automated tests (pytest)
├── docs/                         # Sphinx documentation (17 chapters)
├── examples/                     # reload_pipeline.py (complete), try_library.py (18-step tour),
│                                 #   full_pipeline.py / .ipynb
├── paper/                        # article figure script + expected results
├── data/                         # example data (generated, git-ignored)
└── scripts/                      # helper scripts
```

## Citation

See [CITATION.cff](CITATION.cff). The accompanying SoftwareX manuscript is in
preparation; the code archive DOI is added by the authors after deposition.

```bibtex
@article{arnay2026fuel,
  title   = {LeakSense: A Python library for machine-learning-based fuel leak
             detection in underground storage tanks},
  author  = {Arnay, Rafael and Hern{\'a}ndez-Aceituno, Javier and
             Sigut-Saavedra, Marta and Alay{\'o}n-Miranda, Silvia and
             Toledo-Delgado, Pedro},
  journal = {SoftwareX},
  year    = {2026},
  note    = {In preparation}
}
```

Background publications: Sigut et al. (2014), J. Cleaner Production,
10.1016/j.jclepro.2014.05.070; Alayón, Sigut, Arnay and Toledo (2020), Safety
Science, 10.1016/j.ssci.2020.104874; Toledo et al. (2024), J. Cleaner
Production, 10.1016/j.jclepro.2024.143094.

## Authors

Rafael Arnay, Javier Hernández Aceituno, Marta Sigut Saavedra, Silvia Alayón
Miranda, Pedro Antonio Toledo Delgado — Universidad de La Laguna.
Support: petode@ull.edu.es. Licence: MIT.
