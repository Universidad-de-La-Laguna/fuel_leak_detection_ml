Command-line interface
======================

Generate sequences from a prepared inventory file::

    fuel-leak-detect generate --input inventory.csv --output sequences.pkl --seed 42

Train and save fitted pipelines::

    fuel-leak-detect train --sequences sequences.pkl --leak constant --feature variation --output results --win-sizes 5,14 --seed 42

Reevaluate the exact archived test set::

    fuel-leak-detect evaluate --model-path results/experiment_1 --model-name "Naive Bayes" --win-size 14

Evaluation prints JSON containing MAE, MALE and predictions. It loads the fitted
pipeline, raw test features and original penalty. It does not accept new splits,
seeds or sequence files. Train new experiments through the Python API when using
station/date validation or the tank-disjoint split. Only load trusted model files.
