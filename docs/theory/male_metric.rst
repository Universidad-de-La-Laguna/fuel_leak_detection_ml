MALE: Mean Accumulated Leak Error
==================================

The Mean Accumulated Leak Error (MALE) is a domain-specific evaluation metric
designed for fuel leak detection. Unlike generic classification metrics (accuracy,
F1), MALE incorporates the physical cost of errors in terms of leaked volume.

Motivation
----------

In leak detection, the two types of errors have fundamentally different costs:

1. **False negatives** (missed leaks): the cost is proportional to the volume of
   fuel lost before the alarm is raised. A miss on day 1 of a leak (small volume
   lost) is less costly than a miss on day 14 (large volume lost).

2. **False positives** (false alarms): the cost is an operational disruption
   (inspection, downtime) that is independent of the leak magnitude.

Standard metrics like accuracy treat both error types equally and ignore the
temporal dimension. MALE addresses this asymmetry.

Definition
----------

For a test sequence of :math:`N` windows with predictions :math:`\\hat{y}_i`,
ground truth :math:`y_i`, and leaked volume :math:`v_i`:

.. math::

   MALE = \\frac{1}{N} \\left( \\sum_{i \\in FN} v_i + \\sum_{j \\in FP} p \\right)

where:

- :math:`FN = \\{i : \\hat{y}_i = 0 \\wedge y_i = 1\\}` (false negatives)
- :math:`FP = \\{j : \\hat{y}_j = 1 \\wedge y_j = 0\\}` (false positives)
- :math:`v_i` is the actual leaked volume (litres) at window :math:`i`
- :math:`p` is the false alarm penalty (litres equivalent)

Penalty Selection
-----------------

The penalty parameter :math:`p` controls the trade-off between leak sensitivity
and false alarm tolerance. The library provides a default:

.. math::

   p_{\\text{default}} = (\\max_i v_i + 1) \\cdot N

This default ensures that a single false alarm on a no-leak sequence incurs a
cost exceeding the total possible leak volume, strongly penalising false alarms.
The rationale is that in practice, unnecessary tank inspections are expensive and
disruptive, and operators prefer occasional missed early-stage leaks over
frequent false alarms.

Users can override this with the ``false_alarm_penalty`` parameter to explore
different cost trade-offs::

    training(..., false_alarm_penalty=100.0)   # 100 litres equivalent per false alarm

Properties
----------

- **MALE = 0** for a perfect classifier (no false negatives or false positives).
- MALE is **non-negative**.
- MALE is **not symmetric**: a false negative costs :math:`v_i` (varies by day),
  while a false positive costs :math:`p` (fixed).
- MALE is **sequence-dependent**: the same model can have different MALE values
  on different test sequences, depending on the leak magnitude and timing.

Comparison with Other Metrics
-----------------------------

.. list-table::
   :header-rows: 1
   :widths: 20 20 60

   * - Metric
     - Error Symmetry
     - Domain Awareness
   * - Accuracy
     - Symmetric
     - None
   * - F1 Score
     - Asymmetric (via precision/recall)
     - None
   * - ROC-AUC
     - Symmetric (probability-based)
     - None
   * - **MALE**
     - **Asymmetric (volume-weighted)**
     - **Incorporates leaked volume and alarm penalty**

Usage
-----

MALE is computed automatically during training and stored in the model info JSON.
For manual computation::

    from fuel_leak_detection_ml.evaluation import _compute_MALE_error  # internal API

    male = _compute_MALE_error(
        y_pred=[0, 0, 1, 1],
        y_test=[1, 1, 1, 0],
        y_leaks=[10.0, 15.0, 19.2, 0.0],
        penalty=100.0,
    )
    # male = (10.0 + 15.0 + 100.0) / 4 = 31.25
