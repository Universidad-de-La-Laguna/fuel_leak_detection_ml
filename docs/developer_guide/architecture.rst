Architecture
============

This chapter describes the module structure, data flow, and key design
decisions of the library.

Module Dependency Graph
-----------------------

::

    types.py          (no dependencies -- type definitions only)
       |
       v
    sequences.py      (types)
    features.py       (types, numpy, scipy, pandas)
    models.py         (numpy, sklearn classifiers)
    baseline.py       (numpy, sklearn base classes)
       |
       v
    evaluation.py     (numpy, scipy, sklearn.metrics)
    persistence.py    (types, numpy, json, joblib)
       |
       v
    training.py       (sequences, features, evaluation, persistence, types)
       |
       v
    preprocessing.py  (types, numpy, pandas)
    eda.py            (types, training, numpy, pandas, sklearn, matplotlib)
    visualization.py  (types, numpy, pandas, matplotlib, seaborn, sklearn)
    cli.py            (data_loading, sequences, models, training)
    data_loading.py   (types, pandas)

Data Flow
---------

::

    Excel/CSV files
         |
         v
    get_file_data()          --> list[TankData]
         |
         v
    impute_missing_values()  --> list[TankData]  (optional)
         |
         v
    make_seq_file()          --> sequences.pkl (SequenceFile)
         |
         v
    train_test_splits()      --> dict[int, SplitData]
         |
         v
    train_test_models()      --> experiment_N/ (models + JSON)
         |
         v
    compute_sequence_detection_rate()  --> detection metrics
    bootstrap_ci()                     --> confidence intervals
    compare_models()                   --> statistical tests

Design Decisions
----------------

**Modular architecture**: Each module has a single responsibility. Circular
dependencies are avoided by keeping ``types.py`` dependency-free and having
``training.py`` import from lower-level modules.

**GroupKFold cross-validation**: Windows from the same source sequence are
kept together during cross-validation to prevent temporal leakage within
the CV folds.

**Characteristic function protocol**: Features are registered as plain
callables (no inheritance required), making it trivial to add custom features
without modifying library internals.

**sklearn estimator compatibility**: The ``ThresholdDetector`` baseline follows
the sklearn API (``fit``/``predict``/``predict_proba``), allowing it to pass
through the same ``GridSearchCV`` pipeline as ML models.

**Dual notebook/script support**: Visualization functions detect the runtime
environment (Jupyter vs terminal) and use ``IPython.display`` or ``print``
accordingly, without requiring the user to configure anything.
