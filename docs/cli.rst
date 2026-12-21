Command-Line Interface
======================

The library provides a ``fuel-leak-detect`` command with three subcommands.

Generate Sequences
------------------

Generate sequence files from Excel/CSV inventory data::

    fuel-leak-detect generate --input station1.xlsx station2.xlsx --output sequences.pkl --seed 42

Options:

- ``--input``: One or more Excel/CSV files (required)
- ``--output``: Output pickle file path (required)
- ``--leak-size``: Leak size in litres/day (default: 19.2)
- ``--exclude``: Comma-separated tank IDs to exclude
- ``--seed``: Random seed for reproducibility

Required input format
~~~~~~~~~~~~~~~~~~~~~

The ``generate`` command reads the files with the default settings of
:func:`fuel_leak_detection_ml.data_loading.get_file_data`, which expect the
layout of the Spanish tank-inventory spreadsheets used in the original
studies:

- **Excel files**: data is read from the **second sheet** of each workbook
  (``sheet_index=1``); the first sheet is ignored. **CSV files** are read
  directly.
- One row per tank per day, with the following columns (Spanish names):

  ================================ ==============================================
  Column                           Meaning
  ================================ ==============================================
  ``Tanque``                       Tank identifier
  ``Carburante``                   Fuel type (must be consistent per tank)
  ``C Stock Inicial``              Opening stock (litres)
  ``C Stock Final``                Closing stock (litres)
  ``Ventas``                       Daily sales (litres)
  ``C. Stock teórico``             Theoretical stock (litres)
  ``CVariacion + Otros``           Variation: measured minus theoretical stock
  ================================ ==============================================

Spreadsheets with a different layout (other column names, data on another
sheet) are not configurable from the CLI. Use the Python API instead:
``get_file_data()`` accepts ``column_map``, ``tank_column``, ``fuel_column``
and ``sheet_index`` overrides (see :doc:`user_guide/data_preparation`).

Train Models
------------

Train all ML models on sequence data::

    fuel-leak-detect train --sequences sequences.pkl --leak constant --feature variation --output results/ --seed 42

Options:

- ``--sequences``: Path to sequences pickle file (required)
- ``--leak``: Leak type: ``constant`` or ``variable`` (required)
- ``--feature``: Feature name (required)
- ``--output``: Directory to save results (required)
- ``--win-sizes``: Comma-separated window sizes (default: ``1,5,8,11,14``)
- ``--scoring``: Scoring metric (default: ``roc_auc``)
- ``--validation-ratio``: Test set fraction (default: ``0.1``)
- ``--seed``: Random seed for reproducibility

Available features: ``variation``, ``agr_variation``, ``sales_variation``, ``var_over_sales``, ``filtered_agr_var``, ``window_statistics``, ``diff_variation``, ``cumulative_variation``

See :doc:`user_guide/feature_engineering` for detailed descriptions of each feature.

Evaluate Model
--------------

Evaluate a saved model on test data::

    fuel-leak-detect evaluate --model-path results/experiment_1 --model-name "Naive Bayes" --win-size 5 \
        --sequences sequences.pkl --leak constant --feature variation --seed 42

Options:

- ``--model-path``: Path to experiment directory (required)
- ``--model-name``: Model name as stored (required)
- ``--win-size``: Window size (required)
- ``--sequences``: Path to sequences file (required)
- ``--leak``: Leak type (required)
- ``--feature``: Feature name (required)
- ``--seed``: Random seed for the train/test split (see warning below)

.. warning::

   ``evaluate`` rebuilds the train/test split from the sequence file. Pass
   the **same** ``--seed`` (and ``--validation-ratio``) that was used in the
   ``train`` run that produced the model; otherwise the rebuilt test set may
   contain sequences the model was trained on, silently inflating the
   reported performance.

Global Options
--------------

- ``-v, --verbose``: Enable INFO-level logging (shows training progress)
- ``--debug``: Enable DEBUG-level logging
