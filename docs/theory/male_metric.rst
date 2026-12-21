MALE: Mean Accumulated Leak Error
=================================

MALE is a mean equivalent cost per evaluated window, combining missed daily
leak volume with a configurable false-alarm cost. It is not total actual
spillage, fuel saved, or a calibrated monetary loss.

Definition
----------

For a sequence with N windows:

.. math::

   \mathrm{MALE} = \frac{1}{N}\left(\sum_{i\in FN}v_i + \sum_{j\in FP}p\right).

``v_i`` is the volume leaked on the **last day** of the missed window, not
cumulative volume since onset. For a constant 19.2 L/day leak, a missed window
on day 1 and one on day 14 both contribute 19.2 before division by N.
Summing daily rates over consecutive missed days motivates the metric's name.
``p`` is a conventional false-alarm penalty in litre-equivalents. The reported
unit is litre-equivalents per window. Experiment summaries average sequence
metrics; this differs from pooling windows if sequence lengths differ.

Penalty
-------

By default ``p = (v_max + 1) * N`` where ``v_max`` is the maximum daily leak
volume over the test set in the current evaluation call. This makes a single
false alarm cost more than missing an entire constant-leak sequence. It is
an explicit preference, not an empirically established universal inspection cost.

The article fixes ``p=282.8`` for N=14 and a daily leak of 19.2 L. Supply
``false_alarm_penalty`` explicitly when comparing different test sets: with
variable leakage the default maximum can differ across folds. The saved
experiment retains the chosen penalty for reevaluation. Sensitivity to cost
should be considered before using rankings for decisions.

Manual calculation
------------------

For predictions ``[0,0,1,1]``, labels ``[1,1,1,0]``, daily leak volumes
``[10,15,19.2,0]`` and p=100, the MALE is ``(10+15+100)/4 = 31.25``.
The correctly detected third window adds no cost.
