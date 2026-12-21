#!/usr/bin/env python3
"""Reproducibly regenerate every synthetic-data figure for the article.

A SINGLE training run feeds all figures so they stay mutually consistent
(same models, same seed, same numbers). Configuration matches the figure
captions: 5 tanks, 180 days, window size = 14, 'variation' feature,
'constant' leaks, all 9 library classifiers + the non-ML threshold baseline.

Outputs (all written next to this script):
    model_comparison_data.json   consumed by make_graphical_abstract.py
    model_comparison.pdf         MAE / MALE bars, all 9 classifiers + baseline
    error_by_leak_day.pdf        per-day error after leak onset, 9 + baseline
    confusion_matrices.pdf       3 representative models (NB, RF, GB)

Run: python paper/make_article_figures.py (from a source checkout).
Install the locked Python 3.12 environment in requirements-reproduction.txt.
Four training tanks and one held-out tank; inner CV grouped by tank.

Uses only synthetic data (seed = 42) -- no private data involved.
"""

import glob
import hashlib
import platform
from importlib.metadata import version
import json
import os
import shutil
import tempfile

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sklearn

from fuel_leak_detection_ml import (
    make_seq_file,
    plot_confusion_matrices,
    plot_model_comparison,
    train_test_models,
    train_test_splits,
)
from fuel_leak_detection_ml.baseline import ThresholdDetector
from fuel_leak_detection_ml.models import model_data as ML_MODELS

HERE = os.path.dirname(os.path.abspath(__file__))

# ----------------------------------------------------------------------
# Config (matches the figure captions)
# ----------------------------------------------------------------------
N_TANKS, DAYS, WIN_SIZE, SEED = 5, 180, 14, 42
LEAK, FEATURE = "constant", "variation"
CONFUSION_MODELS = ["Naive Bayes", "Random Forest", "Gradient Boosting"]

# Estimator seeding is handled by train_test_models(random_state=SEED),
# which forwards the seed to every estimator that accepts one.

SHORT = {
    "Naive Bayes": "NB", "Logistic Regression": "LR",
    "Support Vector Machine": "SVM", "Decision Tree": "DT",
    "K Nearest Neighbors": "KNN", "Random Forest": "RF",
    "Multi Layer Perceptron": "MLP", "Gradient Boosting": "GB",
    "Hist Gradient Boosting": "HGB", "Threshold baseline": "Base",
}


def generate_synthetic_tanks(n_tanks, days_per_tank, seed):
    """Realistic synthetic inventory (same generator as examples/full_pipeline.py)."""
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
            final_stock = theor_stock + rng.normal(0, 15)
            start.append(round(start_stock, 1))
            final.append(round(final_stock, 1))
            sales.append(round(daily_sales, 1))
            theor.append(round(theor_stock, 1))
            varia.append(round(final_stock - theor_stock, 1))
            stock = final_stock
        tanks.append({"start": start, "final": final, "sales": sales,
                      "theor": theor, "varia": varia})
    return tanks


def load_model_info(exp_dir, name):
    """Read a saved model_info.json, returning (tests_bin, forecasts, mae, male)."""
    path = os.path.join(exp_dir, f"{name}_{WIN_SIZE}_model_info.json")
    with open(path) as f:
        info = json.load(f)
    return info


def main():
    tanks = generate_synthetic_tanks(N_TANKS, DAYS, SEED)
    tmp = tempfile.mkdtemp(prefix="leaksense_figrun_")
    seq_path = os.path.join(tmp, "sequences.pkl")
    make_seq_file(tanks, seq_path, random_state=SEED)

    models = dict(ML_MODELS)
    models["Threshold baseline"] = {"model": ThresholdDetector, "grid": {}}

    splits = train_test_splits(
        seq_path, LEAK, FEATURE, win_sizes=[WIN_SIZE], random_state=SEED,
        validation_ratio=0.2, split_by='tank')
    results_dir = os.path.join(tmp, "results")
    all_results = train_test_models(
        models, splits, output_path=results_dir,
        input_file_name=seq_path, leak_name=LEAK, char_name=FEATURE,
        random_state=SEED, validation_ratio=0.2, false_alarm_penalty=282.8)

    exp_dir = glob.glob(os.path.join(results_dir, "experiment_*"))[0]

    # ---- per-model CV AUC / mean MAE / MALE --------------------------
    auc = {n: float(all_results[WIN_SIZE][n]["best_score"]) for n in models}
    male = {n: float(np.mean(all_results[WIN_SIZE][n]["error_MALE"])) for n in models}
    mae = {n: float(np.mean(all_results[WIN_SIZE][n]["error_MAE"])) for n in models}
    order = sorted(models, key=lambda n: male[n])  # best MALE first

    split = splits[WIN_SIZE]
    provenance = split[3].split_metadata_
    assert not ({s['tank_id'] for s in provenance['train_sources']} &
                {s['tank_id'] for s in provenance['test_sources']})
    # ---- JSON for the graphical abstract -----------------------------
    rows = [{"model": n, "short": SHORT[n], "AUC": auc[n], "MALE": male[n],
             "MAE": mae[n], "is_baseline": n == "Threshold baseline",
             "best_params": all_results[WIN_SIZE][n]["best_params"],
             "per_sequence_MAE": all_results[WIN_SIZE][n]["error_MAE"],
             "per_sequence_MALE": all_results[WIN_SIZE][n]["error_MALE"]} for n in order]
    with open(os.path.join(HERE, "model_comparison_data.json"), "w") as f:
        json.dump({"meta": {"n_tanks": N_TANKS, "days": DAYS, "win_size": WIN_SIZE,
                            "seed": SEED, "leak": LEAK, "feature": FEATURE,
                            # Exact values depend on the sklearn version; record
                            # the environment the published numbers came from.
                            "sklearn": sklearn.__version__,
                            "numpy": np.__version__, "python": platform.python_version(),
                            "software": "1.1.0", "split_by": "tank", "false_alarm_penalty": 282.8,
                            "n_train_windows": len(split[0]), "n_test_sequences": len(split[6]),
                            "n_test_windows": sum(len(y) for _, y in split[6]),
                            "provenance": provenance,
                            "dependencies": {n: version(n) for n in ['pandas','scipy','matplotlib','joblib']},
                            "script_sha256": hashlib.sha256(open(__file__, 'rb').read()).hexdigest()},
                   "results": rows}, f, indent=2, default=lambda x: x.item() if isinstance(x, np.generic) else str(x))

    # ---- LaTeX table body (\input into tab:results) ------------------
    with open(os.path.join(HERE, "model_comparison_table.tex"), "w") as f:
        f.write("% Auto-generated; do not edit.\n")
        f.write(r"\begin{tabular}{lrrr}\toprule Model & CV AUC & MAE & MALE \\\midrule" + "\n")
        for n in order:
            label = "Threshold Baseline" if n == "Threshold baseline" else n
            f.write(f"{label} & {auc[n]:.4f} & {mae[n]:.4f} & {male[n]:.3f} \\\\\n")

        f.write(r"\bottomrule\end{tabular}" + "\n")

    # ---- Fig: model comparison (all 9 + baseline) --------------------
    comp = {n: {"MAE": mae[n], "MALE": male[n]} for n in order}
    fig = plot_model_comparison(comp, metrics=["MAE", "MALE"])
    fig.savefig(os.path.join(HERE, "model_comparison.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- Fig: confusion matrices (3 representative models) -----------
    y_true, y_pred = {}, {}
    for name in CONFUSION_MODELS:
        info = load_model_info(exp_dir, name)
        tb = info["data"]["tests_bin"]
        fc = info["data"]["y_tests_forecasts"]
        y_true[name] = np.concatenate([np.asarray(t[1]) for t in tb])
        y_pred[name] = np.concatenate([np.asarray(f["y_test_pred"]) for f in fc])
    fig = plot_confusion_matrices(y_true, y_pred, normalize=True)
    fig.savefig(os.path.join(HERE, "confusion_matrices.pdf"), bbox_inches="tight")
    plt.close(fig)

    # ---- Fig: error by day after leak onset (all 9 + baseline) -------
    days = np.arange(1, WIN_SIZE + 1)
    cmap = plt.get_cmap("tab10")
    fig, ax = plt.subplots(figsize=(8, 5))
    ml_names = [n for n in order if n != "Threshold baseline"]
    for i, name in enumerate(ml_names):
        info = load_model_info(exp_dir, name)
        tb = info["data"]["tests_bin"]
        fc = info["data"]["y_tests_forecasts"]
        yt = np.asarray([t[1] for t in tb])
        yp = np.asarray([f["y_test_pred"] for f in fc])
        err = np.mean(np.abs(yt - yp), axis=0)
        ax.plot(days, err, marker="o", ms=4, lw=1.6,
                color=cmap(i % 10), label=SHORT[name])
    # baseline emphasised
    info = load_model_info(exp_dir, "Threshold baseline")
    tb, fc = info["data"]["tests_bin"], info["data"]["y_tests_forecasts"]
    yt = np.asarray([t[1] for t in tb])
    yp = np.asarray([f["y_test_pred"] for f in fc])
    err = np.mean(np.abs(yt - yp), axis=0)
    ax.plot(days, err, marker="s", ms=5, lw=2.6, color="black",
            label="Baseline")
    ax.set_xlabel("Days after leak onset", fontsize=12)
    ax.set_ylabel("Error rate", fontsize=12)
    ax.set_ylim(0, max(0.6, ax.get_ylim()[1]))
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=9, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(os.path.join(HERE, "error_by_leak_day.pdf"), bbox_inches="tight")
    plt.close(fig)

    shutil.rmtree(tmp, ignore_errors=True)

    print("wrote model_comparison_data.json, model_comparison.pdf, "
          "confusion_matrices.pdf, error_by_leak_day.pdf\n")
    print(f"{'model':<26}{'MALE':>8}{'MAE':>8}")
    for n in order:
        print(f"{n:<26}{male[n]:>8.3f}{mae[n]:>8.3f}")


if __name__ == "__main__":
    main()
