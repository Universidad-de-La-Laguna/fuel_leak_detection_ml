#!/usr/bin/env python3
"""Step-by-step guided tour of the fuel_leak_detection_ml library.

This script walks through the entire pipeline interactively, printing
explanations and interpretations at each step. All outputs are saved to
the local ``output/`` directory (git-ignored).

Usage:
    cd fuel_leak_detection_ml
    source venv/bin/activate
    python examples/try_library.py

All generated files go to ./output/ (git-ignored).
Clean up: rm -rf output/
"""

import json
import os
import sys
import warnings

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend: saves to files instead of opening windows
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'output')
PLOTS_DIR = os.path.join(OUTPUT_DIR, 'plots')
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

SEED = 42
SEQ_PATH = os.path.join(OUTPUT_DIR, 'sequences.pkl')
RESULTS_DIR = os.path.join(OUTPUT_DIR, 'results')


def step(n, title):
    print(f"\n{'='*70}")
    print(f"  Step {n}: {title}")
    print(f"{'='*70}\n")


def save_plot(fig, name):
    path = os.path.join(PLOTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f"  [PLOT saved: output/plots/{name}]")


def interpret(text):
    print(f"\n  >> INTERPRETATION: {text}\n")


# ============================================================
# STEP 1
# ============================================================
step(1, "Generate synthetic tank data")

def generate_synthetic_tanks(n_tanks=3, days_per_tank=120, seed=42):
    """Create realistic synthetic fuel tank inventory data."""
    rng = np.random.RandomState(seed)
    tanks = []
    for _ in range(n_tanks):
        capacity = rng.uniform(15000, 40000)
        stock = rng.uniform(0.5, 0.9) * capacity
        start, final, sales, theor, varia = [], [], [], [], []
        for day in range(days_per_tank):
            base_sales = 2500 if day % 7 >= 5 else 1800
            daily_sales = max(0, rng.normal(base_sales, 400))
            if stock < 0.3 * capacity:
                stock += rng.uniform(0.4, 0.6) * capacity
            start_stock = stock
            theor_stock = start_stock - daily_sales
            noise = rng.normal(0, 15)
            final_stock = theor_stock + noise
            start.append(round(start_stock, 1))
            final.append(round(final_stock, 1))
            sales.append(round(daily_sales, 1))
            theor.append(round(theor_stock, 1))
            varia.append(round(final_stock - theor_stock, 1))
            stock = final_stock
        tanks.append({'start': start, 'final': final, 'sales': sales,
                      'theor': theor, 'varia': varia})
    return tanks

tanks = generate_synthetic_tanks(n_tanks=3, days_per_tank=120, seed=SEED)
print(f"Generated {len(tanks)} tanks, {len(tanks[0]['start'])} days each.")
interpret(
    "Each tank is a dictionary with 5 daily time series: opening stock (start),\n"
    "     closing stock (final), fuel dispensed (sales), theoretical stock (theor),\n"
    "     and variation (varia = final - theor). Variation close to zero means no\n"
    "     anomaly; persistent negative variation suggests a fuel leak."
)

# ============================================================
# STEP 2
# ============================================================
step(2, "Inspect data quality (EDA)")

from fuel_leak_detection_ml import summary_statistics, detect_data_quality_issues

stats = summary_statistics(tanks)
print("Key statistics per tank:")
for tid in stats.index:
    row = stats.loc[tid]
    print(f"  Tank {tid}: {int(row['varia_count'])} days, "
          f"varia mean={row['varia_mean']:+.1f} L, std={row['varia_std']:.1f} L, "
          f"NaN={int(row['varia_nan'])}")

interpret(
    "varia_mean close to 0 indicates no systematic fuel loss in the raw data.\n"
    "     varia_std ~15 L is the day-to-day measurement noise.\n"
    "     NaN=0 means no missing data. If NaN>0, use impute_missing_values()."
)

issues = detect_data_quality_issues(tanks)
if len(issues) == 0:
    print("No data quality issues found.")
else:
    print(f"Quality checks found {len(issues)} flags:")
    for _, row in issues.iterrows():
        print(f"  Tank {row['tank_id']}: {row['issue']} -- {row['detail']}")

interpret(
    "'possible_refills' are expected: tanks are periodically replenished.\n"
    "     'variation_outliers' flag days with unusually large variation (>3*std).\n"
    "     These are informational -- they don't prevent training but may\n"
    "     indicate data anomalies worth investigating."
)

from fuel_leak_detection_ml import plot_tank_timeseries
fig = plot_tank_timeseries(tanks[0], tank_name='Tank 0 (synthetic)')
save_plot(fig, '02_tank_timeseries.png')

# ============================================================
# STEP 3
# ============================================================
step(3, "Generate sequences with simulated leaks")

from fuel_leak_detection_ml import make_seq_file, load_seq_file

make_seq_file(tanks, SEQ_PATH, random_state=SEED)
seq_data = load_seq_file(SEQ_PATH)
for leak_type, seqs in seq_data.items():
    print(f"  {leak_type:>10s}: {len(seqs)} sequences of {len(seqs[0]['leaks'])} days each")

interpret(
    "Each sequence is a 42-day window extracted from the tank data.\n"
    "     'normal' = no leak injected (baseline).\n"
    "     'constant' = 19.2 L/day constant leak from day 28 onwards.\n"
    "     'variable' = pressure-dependent leak (proportional to sqrt of stock level).\n"
    "     The ML models will learn to distinguish normal from leak sequences."
)

# ============================================================
# STEP 4
# ============================================================
step(4, "Analyse class balance")

from fuel_leak_detection_ml import sequence_balance_report

balance = sequence_balance_report(seq_data, win_sizes=[5, 10, 14])
print(balance.to_string(index=False))

interpret(
    "leak_ratio = fraction of windows labeled as 'leak' (contains at least\n"
    "     one leak day). 0.67 means 2/3 of windows are leak, 1/3 are no-leak.\n"
    "     This is because normal+leak sequences are combined: each leak sequence\n"
    "     contributes both pre-leak (no-leak) and post-leak (leak) windows.\n"
    "     With this ratio, class_weight='balanced' in the model grid helps."
)

# ============================================================
# STEP 5
# ============================================================
step(5, "Explore feature separability")

from fuel_leak_detection_ml import train_test_splits, compute_separability_metrics

splits = train_test_splits(SEQ_PATH, 'constant', 'variation', [5], random_state=SEED)
X_train, y_train = splits[5][0], splits[5][1]

sep = compute_separability_metrics(X_train, y_train)
print("Per-feature separability (variation, win_size=5):\n")
print("  Feature  Fisher    KS stat  KS p-value   Univ. AUC")
print("  -------  ------    -------  ----------   ---------")
for _, row in sep.iterrows():
    day = int(row['feature_index']) + 1
    print(f"  Day {day}     {row['fisher_ratio']:6.3f}    {row['ks_statistic']:.4f}   "
          f"{row['ks_pvalue']:.2e}    {row['univariate_auc']:.3f}")

interpret(
    "Each feature corresponds to one day's variation within the 5-day window.\n"
    "     Fisher ratio: higher = better class separation. Day 5 (0.697) is the\n"
    "       most discriminative because it is closest to the leak onset.\n"
    "     KS statistic: measures distribution difference between classes.\n"
    "       Values >0.3 with p<0.001 indicate statistically significant separation.\n"
    "     Univariate AUC: how well a single feature alone can classify.\n"
    "       0.5 = random, 1.0 = perfect. Day 5 achieves 0.79, which is good\n"
    "       for a single feature. The model combines all 5 days together."
)

from fuel_leak_detection_ml import plot_feature_distributions, plot_feature_pca, plot_feature_scatter

feat_names = [f'Day {i+1}' for i in range(5)]
fig = plot_feature_distributions(X_train, y_train, feature_names=feat_names)
save_plot(fig, '05a_feature_distributions.png')

fig = plot_feature_scatter(X_train, y_train, feature_names=feat_names, pairs=[(0,4), (1,3), (2,4)])
save_plot(fig, '05b_feature_scatter.png')

fig = plot_feature_pca(X_train, y_train, n_components=2)
save_plot(fig, '05c_pca_projection.png')

# ============================================================
# STEP 6
# ============================================================
step(6, "Train models")

from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from fuel_leak_detection_ml import train_test_models

demo_models = {
    'Naive Bayes': {'model': GaussianNB, 'grid': {}},
    'Logistic Regression': {
        'model': LogisticRegression,
        'grid': [{'C': [0.1, 1.0, 10.0], 'solver': ['liblinear'],
                  'class_weight': [None, 'balanced']}],
    },
}

os.makedirs(RESULTS_DIR, exist_ok=True)
splits = train_test_splits(SEQ_PATH, 'constant', 'variation', [5, 10], random_state=SEED)
results = train_test_models(
    demo_models, splits,
    output_path=RESULTS_DIR,
    input_file_name=SEQ_PATH,
    leak_name='constant',
    char_name='variation',
)

print("Model results:\n")
print(f"  {'Model':<25s} {'Win':>3s}  {'CV Score':>8s}  {'MAE':>8s}  {'MALE':>8s}")
print(f"  {'-'*25} {'---':>3s}  {'--------':>8s}  {'--------':>8s}  {'--------':>8s}")
for ws in sorted(results):
    for name, r in results[ws].items():
        print(f"  {name:<25s} {ws:>3d}  {r['best_score']:>8.4f}  "
              f"{np.mean(r['error_MAE']):>8.4f}  {np.mean(r['error_MALE']):>8.4f}")

interpret(
    "CV Score (ROC-AUC): cross-validated score during hyperparameter search.\n"
    "     Range 0-1, higher is better. >0.85 is good, >0.95 is excellent.\n"
    "  MAE (Mean Absolute Error): fraction of windows misclassified.\n"
    "     0.00 = perfect, 1.00 = all wrong. 0.10 means 10% of windows wrong.\n"
    "  MALE (Mean Accumulated Leak Error): domain-specific metric in litres.\n"
    "     Penalises missed leaks by actual fuel volume lost, and false alarms\n"
    "     by a penalty value. Lower is better. 0.0 = perfect.\n"
    "  Window 10 achieves higher CV scores than window 5 because it has more\n"
    "     context per decision (test-set MAE/MALE are noisier with so few\n"
    "     test sequences)."
)

# Confusion matrices for window=10
from fuel_leak_detection_ml import plot_confusion_matrices
tests_bin_w10 = splits[10][6]
y_true_all, y_pred_all = {}, {}
for name in demo_models:
    model_fitted = GaussianNB().fit(splits[10][0], splits[10][1]) if name == 'Naive Bayes' \
        else LogisticRegression(C=0.1, solver='liblinear').fit(splits[10][0], splits[10][1])
    all_yt, all_yp = [], []
    for X_test, y_test in tests_bin_w10:
        all_yt.extend(y_test)
        all_yp.extend(model_fitted.predict(X_test))
    y_true_all[name] = np.array(all_yt)
    y_pred_all[name] = np.array(all_yp)
fig = plot_confusion_matrices(y_true_all, y_pred_all)
save_plot(fig, '06a_confusion_matrices.png')

# Model comparison dashboard
from fuel_leak_detection_ml import plot_model_comparison
comparison = {}
for name, r in results[10].items():
    comparison[name] = {
        'MAE': float(np.mean(r['error_MAE'])),
        'MALE': float(np.mean(r['error_MALE'])),
        'CV Score': r['best_score'],
    }
fig = plot_model_comparison(comparison)
save_plot(fig, '06b_model_comparison.png')

# ============================================================
# STEP 7
# ============================================================
step(7, "Load saved results from disk")

from fuel_leak_detection_ml import load_experiment_results

exp_dir = os.path.join(RESULTS_DIR, 'experiment_1')
df = load_experiment_results(exp_dir)
print(df[['model', 'win_size', 'best_score', 'mean_MAE', 'mean_MALE']].to_string(index=False))

interpret(
    "This DataFrame is loaded from the JSON files saved during training.\n"
    "     It allows post-hoc analysis without re-training: compare models,\n"
    "     generate plots, or export to LaTeX for the paper."
)

# Error rate by leak day: replicate the core logic to save the plot
exp_dir_1 = os.path.join(RESULTS_DIR, 'experiment_1')
_result_data = []
for _f in sorted(os.listdir(exp_dir_1)):
    if _f.endswith('_model_info.json'):
        _parts = _f.replace('_model_info.json', '').rsplit('_', 1)
        if len(_parts) == 2:
            _mname, _ws = _parts[0], int(_parts[1])
            if _ws != 5:
                continue
            with open(os.path.join(exp_dir_1, _f)) as _fp:
                _info = json.load(_fp)
            _yt = [tb[1] for tb in _info['data']['tests_bin']]
            _yp = [yf['y_test_pred'] for yf in _info['data']['y_tests_forecasts']]
            _er = np.mean(np.abs(np.array(_yt) - np.array(_yp)), axis=0)
            for _d in range(len(_er)):
                _result_data.append({'model': _mname, 'day': _d + 1, 'error_rate': _er[_d]})

if _result_data:
    import pandas as _pd
    _rdf = _pd.DataFrame(_result_data)
    _pivot = _rdf.pivot(index='day', columns='model', values='error_rate').sort_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    _pivot.plot.line(ax=ax, marker='o')
    ax.set_xlabel('Days with leak', fontsize=12)
    ax.set_ylabel('Error rate', fontsize=12)
    ax.set_title('Error Rate by Day After Leak Onset (window=5)')
    ax.set_ylim(bottom=0)
    ax.grid(True, alpha=0.3)
    ax.legend(title='Model')
    fig.tight_layout()
    save_plot(fig, '07_error_by_leak_day.png')

interpret(
    "plot_error_by_leak_day shows how detection accuracy changes with each day\n"
    "     after leak onset. Day 1 = first day of leak, Day N = last day.\n"
    "     Typically error decreases (accuracy improves) over time as more\n"
    "     leak-affected data accumulates in the sliding window.\n"
    "     This plot answers: 'From which day can we reliably detect the leak?'"
)

# ============================================================
# STEP 8
# ============================================================
step(8, "Compute sequence-level detection rate")

from fuel_leak_detection_ml import compute_sequence_detection_rate

tests_bin = splits[10][6]
model = GaussianNB().fit(splits[10][0], splits[10][1])
y_preds = [model.predict(X) for X, _ in tests_bin]

rate = compute_sequence_detection_rate(tests_bin, y_preds)
print(f"  Leak sequences tested:    {rate['n_leak_sequences']}")
print(f"  Correctly detected:       {rate['correct_leak_detections']}")
print(f"  Detection rate:           {rate['leak_detection_rate']:.0%}")
print(f"  Normal sequences tested:  {rate['n_normal_sequences']}")
print(f"  False alarms:             {rate['false_alarms']}")
print(f"  False alarm rate:         {rate['false_alarm_rate']:.0%}")

interpret(
    "This is the PRIMARY metric per UNE-EN 13160-5:2017.\n"
    "  Detection rate: fraction of leak sequences where at least one window\n"
    "     triggered an alarm within 14 days. 100% = all leaks detected.\n"
    "     The standard requires >= 95%.\n"
    "  False alarm rate: fraction of normal sequences where any window was\n"
    "     incorrectly flagged as leak. 0% = no false alarms.\n"
    "     The standard requires <= 5%.\n"
    "  Here: 100% detection but also 100% false alarms (2/2) -- this small synthetic\n"
    "     dataset (only 2 normal + 2 leak test sequences) produces high\n"
    "     variance. With real data (50+ test sequences), rates stabilise."
)

# Detection timeline for first leak sequence
from fuel_leak_detection_ml import plot_detection_timeline
leak_idx = next(i for i, (_, yt) in enumerate(tests_bin) if any(y == 1 for y in yt))
X_seq, y_seq = tests_bin[leak_idx]
y_pred_seq = model.predict(X_seq)
y_prob_seq = model.predict_proba(X_seq)[:, 1]
fig = plot_detection_timeline(y_seq, y_pred_seq, y_probs=y_prob_seq, model_name='Naive Bayes (win=10)')
save_plot(fig, '08_detection_timeline.png')

# Calibration curve
from fuel_leak_detection_ml import plot_calibration_curve
all_yt = np.concatenate([yt for _, yt in tests_bin_w10])
all_probs = np.concatenate([model.predict_proba(X)[:, 1] for X, _ in tests_bin_w10])
fig = plot_calibration_curve(all_yt, all_probs, model_name='Naive Bayes (win=10)')
save_plot(fig, '08b_calibration_curve.png')

# ============================================================
# STEP 9
# ============================================================
step(9, "Bootstrap confidence interval")

from fuel_leak_detection_ml import bootstrap_ci

mae_values = results[10]['Naive Bayes']['error_MAE']
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    ci = bootstrap_ci(mae_values, confidence=0.95, random_state=SEED)

print(f"  Naive Bayes (window=10):")
print(f"  MAE = {ci['mean']:.4f}  (95% CI: [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}])")
print(f"  Based on {len(mae_values)} test sequences.")

interpret(
    "The confidence interval shows the uncertainty of the metric estimate.\n"
    "     MAE=0.2321 means ~23% of windows are misclassified on average.\n"
    "     The 95% CI [0.04, 0.50] is wide because we only have 4 test\n"
    "     sequences. With 50+ sequences the CI narrows significantly.\n"
    "     For the paper, report: 'MAE = 0.23 [0.04, 0.50] (95% CI, n=4)'."
)

# ============================================================
# STEP 10
# ============================================================
step(10, "Repeated evaluation (3 random splits)")

from fuel_leak_detection_ml import repeated_evaluation

rep = repeated_evaluation(
    SEQ_PATH, 'constant', 'variation',
    {'NB': {'model': GaussianNB, 'grid': {}}},
    win_sizes=[5], n_repeats=3, random_state=SEED,
)
s = rep['summary'].iloc[0]
print(f"  Naive Bayes (window=5), 3 independent random splits:")
print(f"  MAE  = {s['mean_MAE']:.4f} +/- {s['std_MAE']:.4f}")
print(f"  MALE = {s['mean_MALE']:.4f} +/- {s['std_MALE']:.4f}")

interpret(
    "Repeated evaluation runs the entire train/test pipeline N times with\n"
    "     different random splits, reporting mean +/- std across all runs.\n"
    "     This answers: 'How stable are the results across different splits?'\n"
    "     MAE = 0.15 +/- 0.06 means the model consistently misclassifies\n"
    "     about 10-21% of windows regardless of which data is in train/test.\n"
    "     Low std = stable results. High std = results depend on the split."
)

# ============================================================
# STEP 11
# ============================================================
step(11, "Detection delay analysis")

from fuel_leak_detection_ml import compute_detection_delay

delay = compute_detection_delay(tests_bin, y_preds)
print(f"  Detected: {delay['n_detected']} leak sequences")
print(f"  Missed:   {delay['n_missed']} leak sequences")
if delay['n_detected'] > 0:
    print(f"  Mean delay:   {delay['mean_delay']:.1f} windows after leak onset")
    print(f"  Median delay: {delay['median_delay']:.1f} windows")
    print(f"  Per-sequence delays: {delay['delays']}")

interpret(
    "Detection delay measures how quickly the model raises an alarm after\n"
    "     a leak starts. A delay of 0 means the very first leak window is\n"
    "     detected. Lower is better. With a 10-day window, a delay of 2\n"
    "     means the alarm came 2 windows (~2 days) after the leak began."
)

# ============================================================
# STEP 12
# ============================================================
step(12, "Statistical model comparison")

from fuel_leak_detection_ml import compare_models, compare_all_models

# Pairwise: Naive Bayes vs Logistic Regression (window=10)
mae_nb = results[10]['Naive Bayes']['error_MAE']
mae_lr = results[10]['Logistic Regression']['error_MAE']

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    pairwise = compare_models(mae_nb, mae_lr, test='wilcoxon')

print("  Pairwise comparison (Wilcoxon signed-rank test):")
print(f"  Naive Bayes vs Logistic Regression (window=10):")
print(f"    Mean MAE difference: {pairwise['mean_diff']:+.4f}")
print(f"    p-value:             {pairwise['p_value']:.4f}")
print(f"    Significant (p<0.05): {pairwise['significant_at_005']}")
print(f"    Effect size (Cohen's d): {pairwise['effect_size']:.3f}")

interpret(
    "The Wilcoxon signed-rank test is a non-parametric paired test.\n"
    "     p < 0.05 means the difference is statistically significant.\n"
    "     Effect size: |d| < 0.2 = negligible, 0.2-0.5 = small,\n"
    "     0.5-0.8 = medium, > 0.8 = large.\n"
    "     Here: with only 4 test sequences the test has low power,\n"
    "     so non-significance is expected. Use 50+ sequences for reliable tests."
)

# ============================================================
# STEP 13
# ============================================================
step(13, "Baseline comparison (ThresholdDetector)")

from fuel_leak_detection_ml import ThresholdDetector

baseline_models = {
    'Threshold (auto)': {'model': ThresholdDetector, 'grid': {}},
    'Naive Bayes': {'model': GaussianNB, 'grid': {}},
}

splits_bl = train_test_splits(SEQ_PATH, 'constant', 'variation', [10], random_state=SEED)
results_bl = train_test_models(baseline_models, splits_bl)

print(f"  {'Model':<25s} {'CV Score':>8s}  {'MAE':>8s}  {'MALE':>8s}")
print(f"  {'-'*25} {'--------':>8s}  {'--------':>8s}  {'--------':>8s}")
for name, r in results_bl[10].items():
    print(f"  {name:<25s} {r['best_score']:>8.4f}  "
          f"{np.mean(r['error_MAE']):>8.4f}  {np.mean(r['error_MALE']):>8.4f}")

interpret(
    "The ThresholdDetector is a non-ML baseline: it sums all feature values\n"
    "     and flags a leak if the sum is below a learned threshold.\n"
    "     Comparing ML models against this baseline quantifies the added\n"
    "     value of machine learning. If ML does not significantly outperform\n"
    "     the threshold baseline, a simpler solution may be preferable."
)

# ============================================================
# STEP 14
# ============================================================
step(14, "Feature importance and learning curves")

from fuel_leak_detection_ml import plot_feature_importance, plot_learning_curves
from sklearn.ensemble import RandomForestClassifier

# Train a Random Forest to get feature importances
rf = RandomForestClassifier(n_estimators=50, max_depth=3, random_state=SEED)
X_tr, y_tr = splits[10][0], splits[10][1]
rf.fit(X_tr, y_tr)

feat_names_10 = [f'Day {i+1}' for i in range(X_tr.shape[1])]
fig = plot_feature_importance(rf, feature_names=feat_names_10, model_name='Random Forest (win=10)')
save_plot(fig, '14a_feature_importance.png')

fig = plot_learning_curves(GaussianNB(), X_tr, np.array(y_tr), cv=3, scoring='roc_auc')
save_plot(fig, '14b_learning_curves.png')

interpret(
    "Feature importance: shows which days in the window contribute most\n"
    "     to the Random Forest's decisions. Later days (closer to leak onset)\n"
    "     typically have higher importance.\n"
    "  Learning curves: training and validation scores vs training set size.\n"
    "     If both curves plateau at a high level = good fit.\n"
    "     If training >> validation = overfitting.\n"
    "     If both are low = underfitting (need better features or model)."
)

# ============================================================
# STEP 15
# ============================================================
step(15, "Outlier detection and preprocessing")

from fuel_leak_detection_ml import detect_outliers, impute_missing_values

outliers = detect_outliers(tanks, column='varia', method='zscore', threshold=3.0)
print(f"  Outliers detected (|z-score| > 3): {len(outliers)}")
if len(outliers) > 0:
    print(f"  Example: Tank {outliers.iloc[0]['tank_id']}, "
          f"Day {outliers.iloc[0]['day']}, value={outliers.iloc[0]['value']:.1f} L")

# Demonstrate imputation on a copy with injected NaN
import copy
tanks_with_nan = copy.deepcopy(tanks)
tanks_with_nan[0]['varia'][10] = float('nan')
tanks_with_nan[0]['varia'][11] = float('nan')
clean = impute_missing_values(tanks_with_nan, method='linear')
print(f"\n  Injected 2 NaN values into Tank 0 variation (days 10-11)")
print(f"  After linear interpolation:")
print(f"    Day 10: {tanks_with_nan[0]['varia'][10]} -> {clean[0]['varia'][10]:.1f}")
print(f"    Day 11: {tanks_with_nan[0]['varia'][11]} -> {clean[0]['varia'][11]:.1f}")

interpret(
    "detect_outliers flags extreme values using z-score, IQR, or MAD methods.\n"
    "  impute_missing_values fills NaN gaps using linear interpolation,\n"
    "     forward fill, or row dropping. Original data is never modified."
)

# ============================================================
# STEP 16
# ============================================================
step(16, "Export results to LaTeX")

from fuel_leak_detection_ml import results_to_latex, load_experiment_results

exp_dir = os.path.join(RESULTS_DIR, 'experiment_1')
df = load_experiment_results(exp_dir)
latex = results_to_latex(
    df[['model', 'win_size', 'best_score', 'mean_MAE', 'mean_MALE']].set_index('model'),
    caption='Model comparison on synthetic data',
    label='tab:results',
)
latex_path = os.path.join(OUTPUT_DIR, 'results_table.tex')
with open(latex_path, 'w') as f:
    f.write(latex)

print(f"  LaTeX table saved to: output/results_table.tex")
print(f"  Preview (first 10 lines):")
for line in latex.split('\n')[:10]:
    print(f"    {line}")

interpret(
    "results_to_latex() exports any DataFrame to a LaTeX table with booktabs\n"
    "     formatting, ready for inclusion in a scientific manuscript.\n"
    "     Copy output/results_table.tex into your paper's .tex source."
)

# ============================================================
# STEP 17
# ============================================================
step(17, "Advanced feature: filtered aggregated variation")

from fuel_leak_detection_ml import make_filtered_agr_variation, register_characteristic

# Create a variant suitable for win_size=8 (first_day must be > window/2)
fav_fn = make_filtered_agr_variation(first_day=5, filter_wide=3)
register_characteristic('filtered_agr_var_w8', fav_fn, overwrite=True)

splits_fav = train_test_splits(SEQ_PATH, 'constant', 'filtered_agr_var_w8', [8], random_state=SEED)
X_fav = splits_fav[8][0]
print(f"  Created 'filtered_agr_var_w8' (first_day=5, filter_wide=3)")
print(f"  Training set: {X_fav.shape[0]} samples x {X_fav.shape[1]} features")

interpret(
    "make_filtered_agr_variation() is a factory that creates a feature\n"
    "     extractor with bound parameters. The 'first_day' parameter splits\n"
    "     the window into a reference portion and a test portion.\n"
    "     Requirement: first_day > win_size / 2.\n"
    "     This returns 3 features: accumulated variation, accumulated leak-day\n"
    "     variation, and probability under normal distribution."
)

# ============================================================
# STEP 18
# ============================================================
step(18, "Leave-one-tank-out cross-validation")

from fuel_leak_detection_ml import leave_one_tank_out

loto = leave_one_tank_out(
    tanks, 'constant', 'variation',
    {'NB': {'model': GaussianNB, 'grid': {}}},
    win_sizes=[5],
)
s = loto['summary'].iloc[0]
print(f"  Leave-one-tank-out ({loto['n_tanks']} tanks, {loto['n_tanks']} folds):")
print(f"  MAE  = {s['mean_MAE']:.4f} +/- {s['std_MAE']:.4f}")
print(f"  MALE = {s['mean_MALE']:.4f} +/- {s['std_MALE']:.4f}")

interpret(
    "This is the strictest evaluation: each fold holds out ALL sequences\n"
    "     from one tank, training on the remaining tanks. This tests whether\n"
    "     the model generalises to entirely unseen tanks, not just unseen\n"
    "     sequences from known tanks. Higher error than repeated_evaluation\n"
    "     indicates the model partially memorises tank-specific patterns."
)

# ============================================================
# DONE
# ============================================================
step("DONE", "All outputs saved to ./output/")

print("Generated files:")
for root, dirs, files in os.walk(OUTPUT_DIR):
    level = root.replace(OUTPUT_DIR, '').count(os.sep)
    indent = '  ' * level
    print(f"{indent}{os.path.basename(root)}/")
    for f in sorted(files):
        size = os.path.getsize(os.path.join(root, f))
        print(f"{indent}  {f} ({size:,} bytes)")

print(f"""
File descriptions:
  sequences.pkl                Pickle file with 42-day sequences (normal + leaks)
  results/experiment_N/
    parameters.json            Training configuration (feature, leak type, etc.)
    <Model>_<win>_model.joblib     Serialised trained sklearn model
    <Model>_<win>_model_info.json  Best hyperparams, CV score, per-sequence errors
  results_table.tex            LaTeX table ready for manuscript inclusion
  plots/
    02_tank_timeseries.png     Stock levels, sales, variation over time
    05a_feature_distributions.png  Per-feature histograms by class
    05b_feature_scatter.png    2D feature pair scatter plots by class
    05c_pca_projection.png     PCA projection with variance explained
    06a_confusion_matrices.png Normalised confusion matrices per model
    06b_model_comparison.png   Bar chart comparing models across metrics
    08_detection_timeline.png  Per-window predictions vs ground truth
    08b_calibration_curve.png  Probability calibration (reliability diagram)
    14a_feature_importance.png Random Forest feature importances
    14b_learning_curves.png    Training/validation score vs dataset size

All files are in output/ which is git-ignored.
Clean up: rm -rf output/
""")
