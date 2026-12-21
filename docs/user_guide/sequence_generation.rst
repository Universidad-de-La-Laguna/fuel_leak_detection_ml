Sequence Generation
===================

Sequence generation transforms raw daily inventory data into fixed-length
temporal sequences suitable for machine learning, following the protocol
defined in **UNE-EN 13160-5:2017**.

Background
----------

The European standard UNE-EN 13160-5:2017 specifies a statistical method
for detecting fuel leaks in underground storage tanks using inventory data.
The method requires:

1. A monitoring period of at least **42 days** per sequence.
2. The first **28 days** are considered leak-free (reference period).
3. A detection window of **14 days** after potential leak onset.
4. A minimum detectable leak rate of **0.8 litres/hour** (19.2 litres/day).

Generating Sequences
--------------------

The :func:`~fuel_leak_detection_ml.sequences.make_seq_file` function extracts
overlapping 42-day windows from the raw data and simulates two types of leaks::

    from fuel_leak_detection_ml import make_seq_file

    make_seq_file(
        tanks,                  # list of tank dictionaries
        'sequences.pkl',        # output file path
        leak_size=19.2,         # litres/day (UNE-EN 13160-5 default)
        leak_start=28,          # day when leaks begin
        sample_length=42,       # total sequence length
        gen_sample_step=14,     # step between consecutive sequences
        detection_deadline=14,  # detection window length
        random_state=42,        # for reproducibility
    )

Sequence Types
--------------

Three types of sequences are generated from each tank's data:

**Normal sequences** (``'normal'``)
    Extracted directly from the inventory data without modification.
    All leak values are zero. These represent the baseline behaviour of
    a tank without any fuel loss.

**Constant leak sequences** (``'constant'``)
    A copy of the normal sequence with a constant-rate leak injected from
    ``leak_start`` onwards. Each day after the start loses exactly
    ``leak_size`` litres. This models a fixed-diameter hole or fitting failure.

    See :doc:`/theory/leak_simulation` for the mathematical formulation.

**Variable leak sequences** (``'variable'``)
    A copy of the normal sequence with a volume-proportional leak. The leak
    rate at each day is proportional to the square root of the current stock
    level, simulating pressure-dependent leakage. The total leak volume over
    the detection period equals the constant leak total.

    See :doc:`/theory/leak_simulation` for the mathematical formulation.

Output Format
-------------

The output is a pickle file containing a dictionary with three keys::

    {
        'normal':   [seq_1, seq_2, ...],   # list of Sequence dicts
        'constant': [seq_1, seq_2, ...],
        'variable': [seq_1, seq_2, ...],
    }

Each sequence is a dictionary with the following keys:

.. list-table::
   :header-rows: 1

   * - Key
     - Type
     - Description
   * - ``leakstart``
     - int
     - Day index when the leak begins (28 by default).
   * - ``leaksize``
     - float
     - Leak rate in litres/day (0 for normal sequences).
   * - ``offset``
     - int
     - Starting position in the original tank data.
   * - ``leaks``
     - list[float]
     - Per-day leak volume (0 for days before leak start).
   * - ``start``, ``final``, ``sales``, ``theor``, ``varia``
     - list[float]
     - Modified daily inventory values (42 values each).

Loading Sequences
-----------------

::

    from fuel_leak_detection_ml import load_seq_file

    seq_data = load_seq_file('sequences.pkl')
    print(f"Normal: {len(seq_data['normal'])} sequences")
    print(f"Constant: {len(seq_data['constant'])} sequences")
    print(f"Variable: {len(seq_data['variable'])} sequences")

.. warning::
   ``load_seq_file`` uses Python's ``pickle`` module internally. Only load
   files from trusted sources, as pickle deserialization can execute arbitrary code.

Parameters Reference
--------------------

All parameters of :func:`~fuel_leak_detection_ml.sequences.make_seq_file` have
defaults derived from UNE-EN 13160-5:2017:

- ``leak_size=19.2``: Section 5.1.4.2.1.4 (0.8 L/h = 19.2 L/day).
- ``leak_start=28``: Section 5.1.4.2.1.1 (minimum 28 leak-free days).
- ``sample_length=42``: ``leak_start + detection_deadline``.
- ``detection_deadline=14``: Section 5.1.4.2.1.4 (336 hours).
- ``gen_sample_step=14``: Section A.2 (non-overlapping step).
