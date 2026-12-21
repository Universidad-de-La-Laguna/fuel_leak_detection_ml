Quick start
===========

From an unpacked source archive::

    python -m pip install .
    python examples/reload_pipeline.py

The example generates synthetic CSV inventory with station IDs and dates,
trains a model with tank-disjoint selection and holdout, saves the entire
pipeline, and verifies that reload preserves predictions and metrics.
Outputs go to a new temporary directory printed by the script.

For numerical reproduction of the article, use Python 3.12 and install
``requirements-reproduction.txt`` before installing the package. Then run::

    python paper/make_article_figures.py

For user-supplied data see :doc:`user_guide/data_preparation`. Arrays returned
by ``train_test_splits`` contain raw features. Every model fitted by
``train_test_models`` includes its own fold-local scaler. Use
``load_model(experiment_path, win_size, model_name)`` for prediction on raw
features from the same extractor/window, or ``test_model(path, size, name)``
for reevaluation of the archived test set. Never load untrusted pickle/joblib
files. Old estimator-only artifacts require retraining with version 1.1.
