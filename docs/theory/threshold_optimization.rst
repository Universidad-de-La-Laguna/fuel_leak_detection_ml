Threshold Optimisation
======================

Probabilistic classifiers output a continuous score (predicted probability)
that must be converted to a binary decision using a threshold. The choice
of threshold directly affects the trade-off between sensitivity (detecting
leaks) and specificity (avoiding false alarms).

Fixed Threshold (0.5)
---------------------

The default classification boundary. A sample is classified as 'leak' if
:math:`P(\\text{leak} | x) \\geq 0.5`. This is optimal when:

- Classes are balanced.
- Misclassification costs are symmetric.

Neither condition holds in leak detection, making 0.5 a useful reference
but rarely the best operational threshold.

Youden's J Statistic
---------------------

Youden's J statistic [1]_ selects the threshold that maximises the sum of
sensitivity and specificity:

.. math::

   J(t) = \\text{TPR}(t) + \\text{TNR}(t) - 1 = \\text{TPR}(t) - \\text{FPR}(t)

.. math::

   t^* = \\arg\\max_t J(t)

where :math:`\\text{TPR}(t)` is the true positive rate (sensitivity) and
:math:`\\text{FPR}(t)` is the false positive rate (1 - specificity) at
threshold :math:`t`.

This criterion maximises the vertical distance from the diagonal on the ROC
curve. It treats false positives and false negatives as equally costly, but
accounts for the classifier's discriminative ability.

**When to use**: When the relative cost of missed leaks and false alarms is
unknown or considered equal.

F1-Optimal Threshold
--------------------

The F1 score is the harmonic mean of precision and recall:

.. math::

   F_1(t) = \\frac{2 \\cdot P(t) \\cdot R(t)}{P(t) + R(t)}

where :math:`P(t)` is precision and :math:`R(t)` is recall at threshold :math:`t`.
The optimal threshold is:

.. math::

   t^* = \\arg\\max_t F_1(t)

This criterion implicitly penalises false positives through precision and false
negatives through recall. It is biased towards the positive class (leak), which
may be appropriate when leak detection is the primary objective.

**When to use**: When the cost of missing a leak is considered higher than the
cost of a false alarm, or when operating on imbalanced data.

Acceptance Criteria
-------------------

Following UNE-EN 13160-5:2017, a detection system is considered acceptable if:

.. math::

   \\text{Recall} \\geq 0.95 \\quad \\text{and} \\quad \\text{Specificity} \\geq 0.95

The library evaluates this acceptance criterion at each of the three thresholds
and reports whether any threshold satisfies it. This is stored as the
``train_accepted`` field in the model info JSON.

Implementation
--------------

The three thresholds are computed in
:func:`~fuel_leak_detection_ml.evaluation._compute_precision`, which is called
automatically during training using cross-validated probabilities. The results
are stored alongside each saved model.

Practical Recommendations
-------------------------

For operational deployment:

1. Use **Youden's J** as the default threshold for balanced cost scenarios.
2. Use the **F1-optimal** threshold when leak detection sensitivity is prioritised.
3. **Never use 0.5** without verifying that the model's probability calibration
   is reliable. Use calibration curves
   (:func:`~fuel_leak_detection_ml.visualization.plot_calibration_curve`) to assess this.
4. Consider **cost-sensitive thresholds** based on the actual financial cost of
   inspections vs fuel loss (domain-dependent, not implemented).

References
----------

.. [1] Youden, W.J. (1950). "Index for rating diagnostic tests".
   *Cancer*, 3(1), 32--35. doi:10.1002/1097-0142

Interpretation limit
--------------------

These threshold summaries describe training CV probabilities only. The
``train_accepted`` flag is not an independent validation or certification.
It does not replace the fitted estimator's decision rule for held-out
predictions. A separately chosen threshold requires separate validation.
