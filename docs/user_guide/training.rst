Training and persistence
========================

Version 1.1 uses raw features in its eight-element split tuple. Slot 3 is an
identity column adapter; scaling is fitted inside each model-selection fold.
Every trained estimator is a ``Pipeline(StandardScaler, model)``. Saved
pipelines accept raw features from the same extractor and window length.

Partitioning
------------

``train_test_splits(..., split_by='pair')`` keeps a normal sequence and its
injected twin on the same side of the outer split and in the same inner CV
group. Other offsets of the same tank may overlap; this is not unseen-tank
validation. The default CV uses at most five groups per fold allocation.

``split_by='tank'`` holds out whole tanks and groups inner CV by tank. At least
three tanks are required. Generated sequence files record tank IDs and offsets;
regenerate old files to use this protocol. Given an explicit seed, requesting
window sizes in a different order does not change a window's source partition.

``leave_one_tank_out`` supplies a separate outer protocol with twin groups
inside the training tanks. Inner grouping in that protocol is by pair, not tank.
Neither protocol establishes station-disjoint performance automatically.

Example
-------

After creating ``sequences.pkl`` as in ``examples/reload_pipeline.py``::

    from sklearn.naive_bayes import GaussianNB
    from fuel_leak_detection_ml import train_test_splits, train_test_models
    splits = train_test_splits('sequences.pkl', 'constant', 'variation',
                               win_sizes=[5, 14], random_state=42, split_by='tank')
    results = train_test_models(
        {'NB': {'model': GaussianNB, 'grid': {}}}, splits,
        output_path='results', input_file_name='sequences.pkl',
        leak_name='constant', char_name='variation', random_state=42,
        false_alarm_penalty=282.8)

Nine default classifiers are available in ``model_data``. A custom estimator
class must follow the sklearn fit/predict/predict_proba contract. Grid keys use
estimator-level parameter names; the library adds the pipeline prefix internally.
Seeds are forwarded to estimators that accept them. Convergence warnings remain
visible; not every grid candidate is guaranteed to converge.

Default models and grids
------------------------

``model_data`` holds nine classifiers with predefined grids (estimator-level
parameter names; the ``model__`` pipeline prefix is added internally):

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Model
     - Hyperparameters tuned
   * - Naive Bayes
     - (none)
   * - Logistic Regression
     - C, penalty, solver, class_weight
   * - Support Vector Machine
     - C (RBF kernel fixed), class_weight
   * - Decision Tree
     - max_depth, min_samples_leaf, class_weight
   * - K Nearest Neighbors
     - n_neighbors
   * - Random Forest
     - n_estimators, max_depth, min_samples_leaf, class_weight
   * - Multi Layer Perceptron
     - hidden_layer_sizes, solver, alpha
   * - Gradient Boosting
     - n_estimators, max_depth, learning_rate, min_samples_leaf
   * - Hist Gradient Boosting
     - max_iter, max_depth, learning_rate, min_samples_leaf, class_weight

See ``models.py`` for the exact value ranges. Any scikit-learn compatible
estimator can be added with the same ``{'model': cls, 'grid': {...}}`` layout,
and the :class:`~fuel_leak_detection_ml.baseline.ThresholdDetector` reference
rule is included the same way::

    from fuel_leak_detection_ml import ThresholdDetector, model_data
    all_models = {**model_data,
                  'Threshold Baseline': {'model': ThresholdDetector, 'grid': {}}}
    results = train_test_models(all_models, splits, random_state=42)

The one-step :func:`~fuel_leak_detection_ml.training.training` function
combines splitting and training when the two-step form is not needed.

Output files
------------

With ``output_path`` set, each run creates a numbered ``experiment_N/``
directory containing ``parameters.json`` (input checksum, seed, scoring,
penalty, selected source partitions, dependency versions), one
``<model>_<win>_model.joblib`` fitted pipeline per model and window, and one
``<model>_<win>_info.json`` with best parameters, CV score, per-sequence
MAE/MALE, archived raw test arrays and forecasts.

Reloading and prediction
------------------------

From a fresh first experiment::

    from fuel_leak_detection_ml import load_model, test_model
    metrics = test_model('results/experiment_1', 14, 'NB')
    pipeline, info = load_model('results/experiment_1', 14, 'NB')
    # prediction = pipeline.predict(raw_features)

Reevaluation uses archived test arrays and the original penalty. It does not
reconstruct a split, refit a scaler or imply new independent validation. New
inputs require the same feature definition/window. Do not scale them twice.
Only load trusted pickle/joblib files. Old estimator-only models require
retraining. Results directories increment to avoid overwriting earlier runs.

The stored manifest records input checksum, selected source partitions when
available, seed, scoring, penalty and dependency versions. Per-model JSON also
contains forecasts and metrics. ``load_experiment_results`` consolidates those
files into a DataFrame. ``train_accepted`` is a training diagnostic at candidate
thresholds and does not select the deployed decision rule or certify compliance.
