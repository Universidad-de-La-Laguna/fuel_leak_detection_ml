CLI Tutorial
============

The ``fuel-leak-detect`` command-line interface provides access to the core
pipeline operations without writing Python code. This is useful for scripting,
batch processing, and quick experimentation.

Installation
------------

The CLI is installed automatically with the package::

    pip install fuel-leak-detection-ml
    fuel-leak-detect --help

Workflow Example
----------------

**Step 1: Generate sequences from Excel data**

::

    fuel-leak-detect generate \
        --input station1.xlsx station2.xlsx \
        --output sequences.pkl \
        --leak-size 19.2 \
        --seed 42

**Step 2: Train models**

::

    fuel-leak-detect -v train \
        --sequences sequences.pkl \
        --leak constant \
        --feature variation \
        --output results/ \
        --win-sizes 5,10,14 \
        --scoring roc_auc \
        --seed 42

The ``-v`` flag enables verbose output (INFO level), showing training progress.

**Step 3: Evaluate a saved model**

::

    fuel-leak-detect evaluate \
        --model-path results/experiment_1 \
        --model-name "Naive Bayes" \
        --win-size 14 \
        --sequences sequences.pkl \
        --leak constant \
        --feature variation \
        --seed 42

Logging Levels
--------------

- Default: only warnings and errors.
- ``-v`` / ``--verbose``: INFO level (training progress, MAE/MALE per model).
- ``--debug``: DEBUG level (detailed internal operations).

Full Reference
--------------

See :doc:`/cli` for the complete list of commands and options.
