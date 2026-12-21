CLI tutorial
============

See :doc:`../cli` for the version 1.1 commands. For a complete synthetic
CSV-to-model workflow, run ``python examples/reload_pipeline.py`` from the
source distribution. It checks date continuity and station identities, trains
with tank-disjoint CV, saves a complete pipeline, and asserts identical
predictions on reevaluation. All generated files remain in a temporary directory.
