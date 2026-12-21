Data Preparation
================

This chapter describes how to prepare tank inventory data for use with the
fuel leak detection pipeline.

Input Data Format
-----------------

Each tank is represented as a Python dictionary with five keys, each mapping
to a list of daily numeric values:

.. list-table::
   :header-rows: 1
   :widths: 15 15 70

   * - Key
     - Unit
     - Description
   * - ``start``
     - litres
     - Opening stock level at the beginning of each day.
   * - ``final``
     - litres
     - Closing stock level at the end of each day.
   * - ``sales``
     - litres
     - Total fuel dispensed during the day.
   * - ``theor``
     - litres
     - Theoretical stock: ``start - sales``. Represents the expected closing
       level if no losses occurred.
   * - ``varia``
     - litres
     - Variation: ``final - theor``. Captures measurement noise, evaporation,
       and potential leaks. This is the primary signal for leak detection.

All five lists must have the same length, and a minimum of 42 days of data
is required to generate at least one sequence.

Loading from Excel or CSV
-------------------------

The :func:`~fuel_leak_detection_ml.data_loading.get_file_data` function reads
tank inventory data from spreadsheet files::

    from fuel_leak_detection_ml import get_file_data

    tanks = get_file_data(
        ['station1_2024.xlsx', 'station2_2024.xlsx'],
        column_map={
            'start': 'Opening Stock',
            'final': 'Closing Stock',
            'sales': 'Sales Volume',
            'theor': 'Theoretical Stock',
            'varia': 'Variation',
        },
        tank_column='Tank ID',
        fuel_column='Fuel Type',
        station_column='Station ID',
        date_column='Date',
        excluded_tanks={'Tank_3'},  # optional: exclude known bad tanks
    )

Both ``.xlsx`` and ``.csv`` formats are supported. File format is detected
automatically from the extension.

Data Quality Inspection
-----------------------

Before generating sequences, it is strongly recommended to inspect the data
for quality issues::

    from fuel_leak_detection_ml import summary_statistics, detect_data_quality_issues

    # Per-tank descriptive statistics
    stats = summary_statistics(tanks)
    print(stats)

    # Automated quality checks: NaN values, negative sales, outliers
    issues = detect_data_quality_issues(tanks)
    print(issues)

See :doc:`eda` for the full set of exploratory analysis tools.

Preprocessing
-------------

If the data contains missing values (NaN) or outliers, use the preprocessing
module before sequence generation::

    from fuel_leak_detection_ml import impute_missing_values, detect_outliers

    # Impute NaN values using linear interpolation
    clean_tanks = impute_missing_values(tanks, method='linear')

    # Detect and inspect outliers (z-score method, threshold=3.0)
    outlier_report = detect_outliers(tanks, column='varia', method='zscore')

Available imputation methods:

- ``'linear'``: Linear interpolation across gaps (default).
- ``'forward'``: Last valid observation carried forward.
- ``'drop'``: Remove days with any NaN (shortens the time series).

Available outlier detection methods:

- ``'zscore'``: Flag values where \|z-score\| > threshold (default).
- ``'iqr'``: Flag values outside ``[Q1 - t*IQR, Q3 + t*IQR]``.
- ``'mad'``: Modified z-score using Median Absolute Deviation (robust to non-normality).

Synthetic Data for Testing
--------------------------

For testing and demonstration purposes, the package includes a script that
generates realistic synthetic tank data::

    python scripts/generate_example_data.py

This produces ``data/example_sequences.pkl`` with 50 sequences of each type
(normal, constant leak, variable leak) from 5 simulated tanks.

Identity and daily continuity
-----------------------------

Use station and date columns whenever possible. Without dates the caller must
ensure one correctly ordered record per day. Duplicate/nonconsecutive dates
are rejected when a date column is supplied. Repeated tank IDs across files
require a station column or explicit ``assume_same_tanks=True`` for fragments
of the same physical tank. The latter is an assertion, not automatic validation.
Dropping an interior day breaks the daily protocol; split continuous segments
or impute before generating sequences. Offline interpolation may use future
values and should not be assumed suitable for streaming detection.
