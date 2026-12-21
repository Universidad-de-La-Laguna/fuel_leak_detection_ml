Leak Simulation
===============

This chapter formally defines the two leak models used to generate synthetic
leak sequences from real inventory data.

Notation
--------

Let :math:`S = (s_0, s_1, \\ldots, s_{L-1})` be a sequence of :math:`L = 42`
daily records, where each record contains:

- :math:`\\text{start}[t]`: opening stock on day :math:`t` (litres)
- :math:`\\text{final}[t]`: closing stock on day :math:`t` (litres)
- :math:`\\text{sales}[t]`: fuel dispensed on day :math:`t` (litres)
- :math:`\\text{theor}[t]`: theoretical stock = :math:`\\text{start}[t] - \\text{sales}[t]`
- :math:`\\text{varia}[t]`: variation = :math:`\\text{final}[t] - \\text{theor}[t]`
- :math:`\\text{leaks}[t]`: leak volume on day :math:`t` (zero for normal sequences)

Let :math:`t_0` denote the leak start day (default: 28) and :math:`\\lambda`
the leak rate (default: 19.2 L/day per UNE-EN 13160-5:2017 Section 5.1.4.2.1.4).

Constant Leak Model
--------------------

The constant leak model simulates a fixed-rate loss of :math:`\\lambda` litres
per day from day :math:`t_0` onwards. The modified values are:

.. math::

   \\text{start}'[t] &= \\text{start}[t] - (t - t_0) \\cdot \\lambda \\quad \\forall t \\geq t_0

   \\text{final}'[t] &= \\text{final}[t] - (t - t_0 + 1) \\cdot \\lambda

   \\text{theor}'[t] &= \\text{theor}[t] - (t - t_0) \\cdot \\lambda

   \\text{varia}'[t] &= \\text{varia}[t] - \\lambda

   \\text{leaks}[t] &= \\lambda

This models a structural defect with a constant flow rate, such as a crack
of fixed dimensions or a loose fitting.

Variable Leak Model
-------------------

The variable leak model simulates pressure-dependent leakage, where the flow
rate is proportional to the square root of the current stock level (analogous
to Torricelli's law for fluid discharge under gravity).

First, a normalisation factor is computed to ensure the total leaked volume
over the detection period matches the constant leak total:

.. math::

   F = \\frac{\\lambda \\cdot (L - t_0)}{\\sum_{t=t_0}^{L-1} \\sqrt{\\text{start}[t]}}

The per-day leak variation and cumulative leak are:

.. math::

   \\delta[t] &= F \\cdot \\sqrt{\\text{start}[t]} \\quad \\forall t \\geq t_0

   C[t] &= \\sum_{\\tau=t_0}^{t} \\delta[\\tau]

The modified values are:

.. math::

   \\text{start}'[t] &= \\text{start}[t] - C[t-1]

   \\text{final}'[t] &= \\text{final}[t] - C[t]

   \\text{theor}'[t] &= \\text{theor}[t] - C[t-1]

   \\text{varia}'[t] &= \\text{varia}[t] - \\delta[t]

   \\text{leaks}[t] &= \\delta[t]

This model produces a higher leak rate when the tank is full and a lower rate
when it is nearly empty, which is physically more realistic than the constant
model.

Edge Cases
----------

If the denominator :math:`\\sum \\sqrt{\\text{start}[t]}` is near zero
(tank nearly empty for the entire detection period), the variable leak
generation raises a ``ValueError`` to prevent division by zero.

Validation
----------

Both models preserve the invariant that the total leaked volume over the
detection period is:

.. math::

   V_{\\text{total}} = \\lambda \\cdot (L - t_0)

This allows fair comparison between constant and variable leak detection
performance, as the integrated leak magnitude is identical.
