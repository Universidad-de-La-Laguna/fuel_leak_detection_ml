# LeakSense — Fuel Leak Detection ML Library

[![CI](https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml/actions/workflows/ci.yml/badge.svg)](https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml/actions/workflows/ci.yml)
[![Python](https://img.shields.io/pypi/pyversions/fuel-leak-detection-ml)](https://pypi.org/project/fuel-leak-detection-ml/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE.txt)

**LeakSense** (`fuel_leak_detection_ml`) is a Python library for detecting fuel leaks in storage tanks using machine learning on inventory data, following the European standard **UNE-EN 13160-5:2017**.

## Architecture

```
                    Excel/CSV files
                         |
                    get_file_data()
                         |
                  impute_missing_values()  [optional]
                         |
                    make_seq_file()  ───────────> sequences.pkl
                         |
                  train_test_splits()
                    /          \
          train_test_models()   EDA tools
          /    |    |    \      (summary_statistics, compute_separability_metrics,
         NB   LR  SVM   RF     plot_feature_pca, plot_feature_scatter, ...)
         DT  KNN  MLP  Baseline
                    \
            compute_sequence_detection_rate()
            compute_detection_delay()
            bootstrap_ci() / compare_models()
            plot_confusion_matrices()
            results_to_latex()
```

## Overview

This library provides a complete machine learning pipeline for fuel leak detection, organized in three main modules:

1. **Sequence Generation** -- Extracts 42-day temporal sequences from tank inventory files and simulates constant and variable volume fuel leaks starting from day 28, as specified in UNE-EN 13160-5:2017.

2. **Model Generation** -- Splits sequences into train/test sets using a sliding window technique, trains nine machine learning classifiers (Naive Bayes, Logistic Regression, SVM, Decision Tree, KNN, Random Forest, MLP, Gradient Boosting, Hist Gradient Boosting) plus a threshold-detector baseline, with hyperparameter optimization via grid search, and evaluates them using domain-specific metrics.

3. **Visualization** -- Generates precision-recall curves, ROC curves, error rate tables, and trend charts for each trained model.

### Key Features

- **Standards-compliant**: Implements the detection protocol defined in UNE-EN 13160-5:2017, including the 14-day detection window requirement.
- **9 ML models + baseline**: Naive Bayes, Logistic Regression, SVM, Decision Tree, KNN, Random Forest, MLP, Gradient Boosting, Hist Gradient Boosting, plus a non-ML threshold detector baseline. Custom sklearn-compatible models supported.
- **8 feature extractors**: Variation, aggregated variation, sales-variation, variation-over-sales, window statistics, diff variation, cumulative variation, filtered aggregated variation. Custom features via `register_characteristic()`.
- **Domain-specific evaluation**: MALE metric (volume-weighted), sequence-level detection rate, detection delay, bootstrap confidence intervals, Wilcoxon/Friedman statistical tests.
- **Rigorous methodology**: GroupKFold cross-validation (prevents temporal leakage), repeated evaluation with multiple random splits, leave-one-tank-out cross-validation, class imbalance handling.
- **Full EDA suite**: Summary statistics, data quality detection, feature separability analysis (Fisher ratio, KS test, PCA, scatter plots), class balance reports.
- **12 visualization types**: Confusion matrices, calibration curves, learning curves, detection timelines, model comparison dashboards, LaTeX table export.
- **CLI and model persistence**: Command-line interface for scripting, save/reload trained models, load experiment results into DataFrames.

## Installation

### From source (current)

```bash
git clone https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml.git
cd fuel_leak_detection_ml
pip install .
```

### From PyPI (upcoming)

```bash
pip install fuel-leak-detection-ml
```

### Dependencies

- Python >= 3.9
- numpy, pandas, scikit-learn, scipy, matplotlib, seaborn, joblib

## Quick Start

### 1. Prepare data

Each tank must be a dictionary with daily inventory values:

```python
tank = {
    'start': [15000.0, 14800.0, ...],   # Opening stock (litres)
    'final': [14800.0, 14600.0, ...],   # Closing stock (litres)
    'sales': [200.0, 200.0, ...],       # Daily sales (litres)
    'theor': [14800.0, 14600.0, ...],   # Theoretical stock (litres)
    'varia': [-0.5, 0.3, ...],          # Variation: final - theoretical
}
tanks = [tank]  # List of tank dictionaries
```

To generate synthetic example data for testing:

```bash
python scripts/generate_example_data.py
```

### 2. Generate sequences

```python
from fuel_leak_detection_ml import make_seq_file, load_seq_file

make_seq_file(tanks, 'sequences.pkl')
```

### 3. Train and test models

```python
from fuel_leak_detection_ml import train_test_splits, train_test_models, model_data

splits = train_test_splits('sequences.pkl', 'constant', 'variation', win_sizes=[5, 10, 14])
train_test_models(model_data, splits, output_path='results/',
                  input_file_name='sequences.pkl', leak_name='constant', char_name='variation')
```

### 4. Test a saved model

```python
from fuel_leak_detection_ml import test_model

test_model('results/experiment_1', win_size=14, model_name='Random Forest',
           tests_bin=splits[14][6], tests_no_bin=splits[14][7])
```

### 5. Visualize results

```python
from fuel_leak_detection_ml import plot_error_by_leak_day

experiment_list = [{'feature': 'Variation', 'leak': 'Constant', 'exp_numbers': ['1']}]
plot_error_by_leak_day('results/', 'experiment_', win_size=14, experiment_list=experiment_list)
```

## Trying the Library

Three levels of documentation are available, from quick overview to hands-on execution:

| Resource | Description | How to use |
|---|---|---|
| [Quick Start](#quick-start) | Minimal code snippets for each pipeline stage | Read above |
| [User Guide](docs/user_guide/) | 8 chapters covering data preparation, sequence generation, features, training, evaluation, EDA, custom extensions, and CLI | `sphinx-build -b html docs docs/_build/html` and open in browser |
| **[Guided Tour](examples/try_library.py)** | Self-contained 18-step script that runs the full pipeline with synthetic data | `python examples/try_library.py` |

### Running the Guided Tour

The fastest way to see the library in action. All output is written to `output/` (git-ignored), so your repository stays clean:

```bash
git clone https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml.git
cd fuel_leak_detection_ml
python -m venv venv && source venv/bin/activate
pip install -e .
python examples/try_library.py
```

The script walks through 18 steps with printed explanations at each stage:

1. **Generate synthetic tank data** (3 tanks, 120 days each)
2. **Inspect data quality** (summary statistics, NaN detection, outlier flags)
3. **Generate sequences** with constant and variable simulated leaks
4. **Analyse class balance** per window size
5. **Explore feature separability** (Fisher ratio, KS test, univariate AUC)
6. **Train models** (Naive Bayes + Logistic Regression as fast demo)
7. **Load saved results** from disk into a DataFrame
8. **Compute sequence-level detection rate** (per UNE-EN 13160-5)
9. **Bootstrap confidence interval** on MAE
10. **Repeated evaluation** (3 random splits with mean and std)
11. **Detection delay analysis** (windows between leak onset and first alarm)
12. **Statistical model comparison** (Wilcoxon signed-rank test, effect size)
13. **Baseline comparison** (non-ML ThresholdDetector vs Naive Bayes)
14. **Feature importance and learning curves** (Random Forest)
15. **Outlier detection and preprocessing** (z-score flags, NaN imputation)
16. **Export results to LaTeX** (booktabs table for the manuscript)
17. **Advanced feature: filtered aggregated variation** (factory extractor)
18. **Leave-one-tank-out cross-validation** (generalisation to unseen tanks)

After execution, all generated files are in `output/`:

```
output/
  sequences.pkl
  results/
    experiment_1/
      Naive Bayes_5_model.joblib
      Naive Bayes_5_model_info.json
      ...
```

Clean up: `rm -rf output/`

### Other Examples

| File | Description |
|---|---|
| [`examples/full_pipeline.py`](examples/full_pipeline.py) | Complete pipeline with custom features (writes to `/tmp`) |
| [`examples/full_pipeline.ipynb`](examples/full_pipeline.ipynb) | Same pipeline as Jupyter notebook (for Colab or local Jupyter) |
| [`examples/penalty_sensitivity.py`](examples/penalty_sensitivity.py) | MALE penalty sensitivity analysis (ranking stability) |
| [`scripts/generate_example_data.py`](scripts/generate_example_data.py) | Generate `data/example_sequences.pkl` for other experiments |

### Command-Line Interface

The library also provides a CLI for scripting and batch processing:

```bash
# Generate sequences from Excel data
fuel-leak-detect generate --input station.xlsx --output sequences.pkl --seed 42

# Train all default models
fuel-leak-detect -v train --sequences sequences.pkl --leak constant \
    --feature variation --output results/ --win-sizes 5,10,14 --seed 42

# Evaluate a saved model (use the SAME --seed as the train run,
# otherwise the rebuilt test set may overlap the training data)
fuel-leak-detect evaluate --model-path results/experiment_1 \
    --model-name "Naive Bayes" --win-size 14 \
    --sequences sequences.pkl --leak constant --feature variation --seed 42
```

Note: `generate` expects the spreadsheet layout of the original Spanish inventory files — Excel data on the **second sheet**, with Spanish column names (`Tanque`, `Carburante`, `C Stock Inicial`, `C Stock Final`, `Ventas`, `C. Stock teórico`, `CVariacion + Otros`). For other layouts, use `get_file_data()` from the Python API, which accepts `column_map` and `sheet_index` overrides (see [docs/cli.rst](docs/cli.rst)).

## Available Models

| Model | Hyperparameters Tuned | Class Weight |
|---|---|---|
| Naive Bayes | -- | -- |
| Logistic Regression | C, penalty, solver | balanced option |
| Support Vector Machine | C (RBF kernel fixed) | balanced option |
| Decision Tree | max_depth, min_samples_leaf | balanced option |
| K Nearest Neighbors | n_neighbors | -- |
| Random Forest | n_estimators, max_depth, min_samples_leaf | balanced option |
| Multi Layer Perceptron | hidden_layer_sizes, solver, alpha | -- |
| Gradient Boosting | n_estimators, max_depth, learning_rate | -- |
| Hist Gradient Boosting | max_iter, max_depth, learning_rate | balanced option |
| Threshold Detector (baseline) | auto_threshold | -- |

Custom models compatible with the scikit-learn API can be added at runtime. See [Custom Extensions](docs/user_guide/custom_extensions.rst).

## Feature Extraction Methods

| Method | Key | Dimensions | Description |
|---|---|---|---|
| Variation | `variation` | *W* | Raw daily variation values within the window |
| Aggregated Variation | `agr_variation` | 1 | Sum of variation values within the window |
| Sales + Variation | `sales_variation` | 2*W* | Concatenation of sales and variation vectors |
| Variation / Sales | `var_over_sales` | *W* | Ratio of variation to sales per day |
| Window Statistics | `window_statistics` | 8 | Mean, std, min, max, range, skewness, sign changes, trend |
| Diff Variation | `diff_variation` | *W*-1 | First difference of variation (rate of change) |
| Cumulative Variation | `cumulative_variation` | *W* | Running sum (steady decrease indicates leak) |
| Filtered Aggregated Var. | `filtered_agr_var` | 3 | Statistical filtering with probability estimation |

Where *W* = window size. Custom features can be registered with `register_characteristic()`.

## Evaluation Metrics

- **MAE** (Mean Absolute Error): Binary prediction error per window.
- **MALE** (Mean Accumulated Leak Error): Penalizes false negatives by actual leaked volume and false positives by a configurable penalty. This domain-specific metric reflects the real cost of missed detections.
- **Sequence-level detection rate**: Fraction of leak sequences where at least one window triggers an alarm (per UNE-EN 13160-5).
- **Detection delay**: Number of windows between leak onset and first alarm.
- **Bootstrap confidence intervals**: Mean with 95% CI for any metric.
- **Statistical model comparison**: Wilcoxon signed-rank test (pairwise) and Friedman test (multi-model).
- **Threshold optimization**: Fixed (0.5), Youden's J statistic, and F1-score optimal thresholds.

## Project Structure

```
fuel_leak_detection_ml/
  src/fuel_leak_detection_ml/
    __init__.py              # Public API (40 exports)
    baseline.py              # ThresholdDetector (non-ML baseline)
    cli.py                   # Command-line interface
    data_loading.py          # Excel/CSV reader
    eda.py                   # Exploratory data analysis
    evaluation.py            # Metrics: MAE, MALE, detection rate, bootstrap CI
    features.py              # 8 feature extractors + custom registration
    models.py                # 9 ML model configurations
    persistence.py           # Model save/load
    preprocessing.py         # NaN imputation, outlier detection
    sequences.py             # UNE-EN 13160-5 sequence generation
    training.py              # GroupKFold training pipeline
    types.py                 # TypedDict definitions
    visualization.py         # 12 plot types (ROC, PR, confusion, calibration, ...)
  tests/                     # 289 automated tests (pytest)
  docs/                      # Sphinx documentation (17 chapters)
  examples/                  # Reproducible examples (script + notebook)
  scripts/                   # Utility scripts (synthetic data generation)
  data/                      # Example data files (generated, git-ignored)
```

## Related Publications

This library codifies the methodology developed across three prior publications:

1. Sigut, M., Alayón, S., Hernández, E. (2014). "Applying pattern classification techniques to the early detection of fuel leaks in petrol stations". *Journal of Cleaner Production*, 80, 262-270. [doi:10.1016/j.jclepro.2014.05.070](https://doi.org/10.1016/j.jclepro.2014.05.070)

2. Alayón, S., Sigut, M., Arnay, R., Toledo, P. (2020). "Time windows: The key to improving the early detection of fuel leaks in petrol stations". *Safety Science*, 130, 104874. [doi:10.1016/j.ssci.2020.104874](https://doi.org/10.1016/j.ssci.2020.104874)

3. Toledo, P., Arnay, R., Hernández, J., Sigut, M., Alayón, S. (2024). "Towards a more realistic approach to the problem of detecting fuel leaks in filling stations: Mixed time windows". *Journal of Cleaner Production*, 468, 143094. [doi:10.1016/j.jclepro.2024.143094](https://doi.org/10.1016/j.jclepro.2024.143094)

## Citation

If you use this software in your research, please cite:

```bibtex
@article{arnay2026fuel,
  title = {TODO: add upon acceptance},
  author = {Arnay, Rafael and Hern{\'a}ndez Aceituno, Javier and Sigut Saavedra, Marta and Alay{\'o}n Miranda, Silvia and Toledo Delgado, Pedro Antonio},
  journal = {SoftwareX},
  year = {2026},
  doi = {TODO: add upon acceptance}
}
```

## License

This project is licensed under the MIT License. See [LICENSE.txt](LICENSE.txt) for details.

## Authors

- Rafael Arnay (rarnayde@ull.edu.es)
- Javier Hernández Aceituno (jhernaac@ull.edu.es)
- Marta Sigut Saavedra (marsigut@ull.edu.es)
- Silvia Alayón Miranda (salayon@ull.edu.es)
- Pedro Antonio Toledo Delgado (petode@ull.edu.es)

Universidad de La Laguna, Spain
