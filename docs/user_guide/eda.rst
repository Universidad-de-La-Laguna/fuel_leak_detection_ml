Exploratory Data Analysis
=========================

The EDA module provides tools for inspecting data, understanding feature
distributions, and assessing class separability before training models.

Raw Data Exploration
--------------------

**Tank time series**::

    from fuel_leak_detection_ml import plot_tank_timeseries
    fig = plot_tank_timeseries(tanks[0], tank_name='Station 1 Tank A')

Produces a three-panel figure showing stock levels, sales, and variation
over time.

**Summary statistics**::

    from fuel_leak_detection_ml import summary_statistics
    stats = summary_statistics(tanks)

Returns a DataFrame with per-tank mean, std, min, max, count, and NaN count
for each variable.

**Data quality report**::

    from fuel_leak_detection_ml import detect_data_quality_issues
    issues = detect_data_quality_issues(tanks)

Flags NaN values, negative sales, refill events, variation outliers, and
tanks with insufficient data length.

Class Balance
-------------

::

    from fuel_leak_detection_ml import sequence_balance_report

    balance = sequence_balance_report(seq_data, win_sizes=[5, 10, 14])
    print(balance)

Shows total windows, leak/no-leak counts, and leak ratio for each window
size. Class imbalance is common in leak detection (most windows are
no-leak) and should be considered when choosing evaluation metrics.

Feature Space Separability
--------------------------

These tools help determine whether the chosen features can distinguish
leak from no-leak windows, and guide feature selection.

**Separability metrics**::

    from fuel_leak_detection_ml import compute_separability_metrics

    sep = compute_separability_metrics(X_train, y_train)
    print(sep.sort_values('fisher_ratio', ascending=False))

Returns per-feature:

- **Fisher's discriminant ratio**: :math:`(\\mu_1 - \\mu_0)^2 / (\\sigma_1^2 + \\sigma_0^2)`.
  Higher = better separation.
- **KS statistic**: Kolmogorov-Smirnov two-sample test. Measures the maximum
  distance between class distributions.
- **Univariate AUC**: ROC-AUC of a single-feature classifier. Always >= 0.5.

**Feature distribution plots**::

    from fuel_leak_detection_ml import plot_feature_distributions
    fig = plot_feature_distributions(X_train, y_train,
                                      feature_names=[f'Day {i}' for i in range(5)])

Overlapping histograms showing how each feature's distribution differs between
the two classes.

**Feature scatter plots**::

    from fuel_leak_detection_ml import plot_feature_scatter
    fig = plot_feature_scatter(X_train, y_train, pairs=[(0,1), (2,3)])

2D scatter plots of feature pairs, coloured by class. Useful for visually
identifying clusters, overlap regions, and potential decision boundaries.

**PCA projection**::

    from fuel_leak_detection_ml import plot_feature_pca
    fig = plot_feature_pca(X_train, y_train, n_components=2)

Projects the feature space onto the first two (or three) principal components.
The title shows the percentage of variance explained. If classes overlap
completely in PCA space, consider using different features or a nonlinear
classifier.

**Feature importance** (after training)::

    from fuel_leak_detection_ml import plot_feature_importance
    fig = plot_feature_importance(trained_rf_model,
                                  feature_names=[f'Day {i}' for i in range(5)],
                                  model_name='Random Forest')

Supports models with ``feature_importances_`` (RF, DT) or ``coef_`` (LR).
