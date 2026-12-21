Evaluation
==========

This chapter describes the evaluation metrics, statistical comparison methods,
and diagnostic tools available for assessing model performance.

Window-Level Metrics
--------------------

**Mean Absolute Error (MAE)**

Binary prediction error averaged over all windows in a test sequence:

.. math::

   MAE = \\frac{1}{N} \\sum_{i=1}^{N} |y_i - \\hat{y}_i|

where :math:`y_i \\in \\{0, 1\\}` is the ground truth and
:math:`\\hat{y}_i \\in \\{0, 1\\}` is the prediction.

**Mean Accumulated Leak Error (MALE)**

A domain-specific metric that asymmetrically penalises missed leaks and
false alarms:

.. math::

   MALE = \\frac{1}{N} \\left( \\sum_{i \\in FN} v_i + \\sum_{j \\in FP} p \\right)

where :math:`v_i` is the actual leaked volume (litres) at missed-leak window
:math:`i`, :math:`p` is the false alarm penalty, :math:`FN` is the set of
false negatives, and :math:`FP` is the set of false positives.

The default penalty is ``(max_leak_volume + 1) * n_windows``, making a single
false alarm on a no-leak sequence cost more than the total leak volume. This
can be overridden with the ``false_alarm_penalty`` parameter.

See :doc:`/theory/male_metric` for a detailed derivation and justification.

Sequence-Level Metrics
----------------------

**Sequence-Level Detection Rate**

Following UNE-EN 13160-5:2017, a leak sequence is considered correctly detected
if **at least one** window in the test portion is classified as 'leak'::

    from fuel_leak_detection_ml import compute_sequence_detection_rate

    y_preds = [model.predict(X) for X, _ in tests_bin]
    result = compute_sequence_detection_rate(tests_bin, y_preds)
    print(f"Detection rate: {result['leak_detection_rate']:.2%}")
    print(f"False alarm rate: {result['false_alarm_rate']:.2%}")

**Detection Delay**

For correctly detected leak sequences, measures how many windows elapsed
between the first leak window and the first alarm::

    from fuel_leak_detection_ml import compute_detection_delay

    delay = compute_detection_delay(tests_bin, y_preds)
    print(f"Mean delay: {delay['mean_delay']:.1f} windows")
    print(f"Detected: {delay['n_detected']}, Missed: {delay['n_missed']}")

Threshold Optimisation
----------------------

The library computes predictions at three threshold values:

1. **Fixed threshold** (0.5): Standard classification boundary.
2. **Youden's J statistic**: Maximises sensitivity + specificity - 1 on the
   ROC curve. See :doc:`/theory/threshold_optimization`.
3. **F1-optimal threshold**: Maximises the F1 score on the precision-recall curve.

These are computed automatically during training and stored in the model info.

Confidence Intervals
--------------------

All metrics can be augmented with bootstrap confidence intervals::

    from fuel_leak_detection_ml import bootstrap_ci

    mae_values = [0.12, 0.08, 0.15, 0.10, 0.09]  # per-sequence MAE
    ci = bootstrap_ci(mae_values, confidence=0.95, n_bootstrap=1000, random_state=42)
    print(f"MAE = {ci['mean']:.4f} [{ci['ci_lower']:.4f}, {ci['ci_upper']:.4f}] (95% CI)")

.. note::
   Bootstrap confidence intervals with fewer than 10 sequences may be
   unreliable due to limited resampling diversity. Report the number of
   test sequences alongside confidence intervals.

Statistical Model Comparison
-----------------------------

**Pairwise comparison** (two models)::

    from fuel_leak_detection_ml import compare_models

    result = compare_models(mae_model_a, mae_model_b, test='wilcoxon')
    print(f"p-value: {result['p_value']:.4f}")
    print(f"Significant at 0.05: {result['significant_at_005']}")
    print(f"Effect size (Cohen's d): {result['effect_size']:.3f}")

**Multi-model comparison** (three or more models)::

    from fuel_leak_detection_ml import compare_all_models

    errors = {
        'Naive Bayes': mae_nb,
        'Random Forest': mae_rf,
        'SVM': mae_svm,
    }
    result = compare_all_models(errors)
    print(f"Friedman chi-square: {result['statistic']:.2f}")
    print(f"p-value: {result['p_value']:.4f}")
    print(f"Mean ranks: {result['mean_ranks']}")

The Friedman test is a non-parametric alternative to repeated-measures ANOVA,
appropriate for comparing multiple classifiers across multiple test sequences.

Diagnostic Plots
----------------

**Calibration curves** assess whether predicted probabilities match observed
frequencies::

    from fuel_leak_detection_ml import plot_calibration_curve
    plot_calibration_curve(y_true, y_probs[:, 1], model_name='Random Forest')

**Learning curves** diagnose underfitting vs overfitting::

    from fuel_leak_detection_ml import plot_learning_curves
    plot_learning_curves(model, X_train, y_train, scoring='roc_auc')

**Confusion matrices** provide a compact summary of classification errors::

    from fuel_leak_detection_ml import plot_confusion_matrices
    plot_confusion_matrices(
        {'NB': y_true, 'RF': y_true},
        {'NB': y_pred_nb, 'RF': y_pred_rf},
    )

**Detection timeline** visualises per-window predictions on a single sequence::

    from fuel_leak_detection_ml import plot_detection_timeline
    plot_detection_timeline(y_test, y_pred, y_probs=probs[:, 1], model_name='RF')

Exporting Results
-----------------

**LaTeX tables** for direct inclusion in manuscripts::

    from fuel_leak_detection_ml import results_to_latex
    latex = results_to_latex(results_df, caption='Model comparison', label='tab:results')

**Model comparison dashboard**::

    from fuel_leak_detection_ml import plot_model_comparison
    plot_model_comparison({
        'NB': {'MAE': 0.15, 'MALE': 2.0, 'Detection Rate': 0.85},
        'RF': {'MAE': 0.08, 'MALE': 1.2, 'Detection Rate': 0.95},
    })

Sampling units and interpretation
---------------------------------

Bootstrap and paired tests assume suitable independent units. Normal/leak twins,
overlapping offsets and random splits of the same records are dependent.
Holm correction controls multiplicity under valid component tests; it does not
repair pseudoreplication. ``compliance_days`` evaluates one supplied error curve,
not both detection and false-alarm regulatory criteria. Fix the MALE penalty
when comparing different test sets. Use ``test_model(path, size, name)`` for
reevaluation of archived test data with its original penalty.
