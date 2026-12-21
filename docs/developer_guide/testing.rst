Testing
=======

The library uses ``pytest`` for all testing. This chapter explains how to
run tests, interpret results, and add new tests.

Running Tests
-------------

::

    # All tests
    pytest tests/ -v

    # With coverage report
    pytest tests/ --cov=fuel_leak_detection_ml --cov-report=term-missing

    # Single test file
    pytest tests/test_features.py -v

    # Single test class or function
    pytest tests/test_evaluation.py::TestComputeMALEError -v

Test Structure
--------------

Tests are organised by module:

.. list-table::
   :header-rows: 1
   :widths: 35 20 45

   * - Test file
     - Module tested
     - Focus
   * - ``test_sequences.py``
     - sequences.py
     - Sequence generation, file I/O, leak injection correctness
   * - ``test_features.py``
     - features.py
     - All 8 built-in features, registry, filtered_agr_var factory
   * - ``test_windows.py``
     - training.py (windows)
     - Window extraction, training set construction, group tracking
   * - ``test_training.py``
     - training.py (pipeline)
     - Splits, model training, file persistence, reproducibility
   * - ``test_evaluation.py``
     - evaluation.py
     - MAE, MSE, MALE, threshold optimisation, detection rate, delay
   * - ``test_statistical.py``
     - evaluation.py
     - Bootstrap CI, Wilcoxon, Friedman, effect size
   * - ``test_persistence.py``
     - persistence.py
     - Model dump/load round-trip, parameter serialisation
   * - ``test_baseline.py``
     - baseline.py
     - ThresholdDetector unit + pipeline integration
   * - ``test_preprocessing.py``
     - preprocessing.py
     - NaN imputation, outlier detection (3 methods)
   * - ``test_eda.py``
     - eda.py
     - Summary statistics, quality issues, separability metrics, plots
   * - ``test_visualization.py``
     - visualization.py
     - Confusion matrices, detection timeline, model dashboard, LaTeX
   * - ``test_analytical.py``
     - visualization.py
     - Feature importance, calibration curves, learning curves
   * - ``test_validation.py``
     - sequences.py, training.py
     - Input validation (bad tanks, invalid parameters)
   * - ``test_pipeline_integration.py``
     - (multiple)
     - Cross-module integration: precision metrics, detection rate, baseline

Shared fixtures are defined in ``conftest.py``:

- ``synthetic_tanks``: 2 tanks, 100 days each, deterministic.
- ``seq_file_path``: Temporary pickle file generated from synthetic tanks.
- ``seq_data``: Loaded sequence dictionary.
- ``sample_normal_sequence``, ``sample_constant_sequence``: Single sequences.
- ``sample_window``: Minimal 3-day window for unit tests.

Writing New Tests
-----------------

1. Place the test file in ``tests/``.
2. Use existing fixtures from ``conftest.py`` where possible.
3. Use ``matplotlib.use('Agg')`` at the top of files that test plotting functions.
4. For training pipeline tests, use ``GaussianNB`` (fastest model) with
   ``random_state=42`` for reproducibility.
5. Close matplotlib figures after assertions: ``plt.close(fig)``.

Coverage Targets
----------------

- Core modules (evaluation, features, training, sequences, baseline): >95%.
- Visualization: >60% (matplotlib rendering is not fully testable).
- CLI: smoke tests for ``--help`` (0% currently, acceptable for library code).
