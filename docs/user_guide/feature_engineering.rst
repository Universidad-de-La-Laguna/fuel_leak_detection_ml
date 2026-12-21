Feature Engineering
===================

Feature extraction transforms raw sequence windows into numeric feature vectors
suitable for machine learning classifiers. The library provides eight built-in
feature extractors and supports user-defined custom features.

Sliding Window Approach
-----------------------

Each sequence is divided into overlapping windows of size ``win_size`` days.
For each window, a **characteristic function** computes a feature vector from
the inventory values within that window.

The choice of window size affects the trade-off between:

- **Temporal resolution**: Smaller windows detect leaks sooner but provide less
  context for the classifier.
- **Feature richness**: Larger windows contain more data points per feature vector,
  potentially improving discrimination, but reducing the number of training samples.

Typical values: 1, 5, 8, 11, 14 days.

Built-in Feature Extractors
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 15 65

   * - Name (``char_name``)
     - Dimensionality
     - Description
   * - ``variation``
     - *W*
     - Raw daily variation values within the window. The most direct feature:
       each element is one day's ``varia`` value.
   * - ``agr_variation``
     - 1
     - Sum of variation values within the window. Aggregates the signal into a
       single scalar. Positive = net gain, negative = net loss.
   * - ``sales_variation``
     - 2\ *W*
     - Concatenation of daily sales and variation vectors. Provides both the
       demand pattern and the residual signal.
   * - ``var_over_sales``
     - *W*
     - Ratio of variation to sales per day: ``varia[i] / max(1, -sales[i])``.
       Normalizes variation by activity level; a tank with high sales naturally
       has higher absolute variation.
   * - ``window_statistics``
     - 8
     - Statistical summary of the variation column: mean, standard deviation,
       minimum, maximum, range, skewness, number of sign changes, and linear
       trend slope. Captures distributional properties rather than raw values.
   * - ``diff_variation``
     - *W* - 1
     - First difference of the variation series: ``varia[i] - varia[i-1]``.
       Captures changes in the rate of variation. A sudden negative shift may
       indicate the onset of a leak.
   * - ``cumulative_variation``
     - *W*
     - Cumulative sum of variation within the window. A steadily decreasing
       cumulative sum is a strong indicator of ongoing fuel loss.
   * - ``filtered_agr_var``
     - 3
     - Filtered aggregated variation with outlier removal, rolling mean filter,
       and probability estimation using a normal distribution. Requires
       ``first_day > win_size / 2`` (i.e., the reference portion must be
       larger than the test portion). Use the factory function
       :func:`~fuel_leak_detection_ml.features.make_filtered_agr_variation`
       to configure the ``first_day`` parameter.

Where *W* = ``win_size``.

.. note::
   Feature dimensionality varies between extractors. ``agr_variation`` produces
   a single scalar regardless of window size, while ``variation`` produces *W*
   features. This means model performance and comparison are **not directly
   comparable** across features with different dimensionalities -- a model trained
   on 1 feature has a fundamentally different capacity than one trained on 2W.
   When comparing features, consider normalising by dimensionality or using
   metrics that account for model complexity.

Feature Selection Guidance
--------------------------

- For **interpretability**, use ``variation`` or ``window_statistics``.
- For **maximum information**, use ``sales_variation`` (2W features).
- For **robustness to noise**, use ``window_statistics`` (statistical aggregates).
- For **trend detection**, use ``cumulative_variation`` or ``diff_variation``.
- For **normalised signals**, use ``var_over_sales``.

Registering Custom Features
----------------------------

Any callable that takes a window dictionary and returns a numeric list or scalar
can be registered as a custom feature::

    from fuel_leak_detection_ml import register_characteristic

    def rolling_std(window):
        """Standard deviation of variation in a rolling sub-window."""
        import numpy as np
        v = np.array(window['varia'])
        if len(v) < 3:
            return [float(np.std(v))]
        stds = [float(np.std(v[max(0,i-2):i+1])) for i in range(len(v))]
        return stds

    register_characteristic('rolling_std', rolling_std)

    # Now usable in training:
    splits = train_test_splits('sequences.pkl', 'constant', 'rolling_std',
                                win_sizes=[5], random_state=42)

Custom features must satisfy:

1. Accept a single argument: a dictionary with keys ``'start'``, ``'final'``,
   ``'sales'``, ``'theor'``, ``'varia'`` (each a list of floats).
2. Return a ``list[float]`` or a single ``float``.
3. Return the **same number of values** for every input window of a given size.

Analysing Feature Quality
--------------------------

Use the EDA tools to evaluate how well features separate the classes::

    from fuel_leak_detection_ml import compute_separability_metrics

    sep = compute_separability_metrics(X_train, y_train)
    print(sep[['feature_index', 'fisher_ratio', 'univariate_auc']])

See :doc:`eda` for scatter plots, PCA projections, and distribution comparisons.
