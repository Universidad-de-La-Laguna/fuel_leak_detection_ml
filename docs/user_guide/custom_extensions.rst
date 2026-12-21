Custom Extensions
=================

The library is designed to be extensible at two key points: feature extraction
and model selection. This chapter shows how to integrate your own components.

Custom Feature Functions
------------------------

Any Python callable can be used as a feature extractor, provided it conforms
to the characteristic function protocol:

**Protocol**:

- Input: a dictionary with keys ``'start'``, ``'final'``, ``'sales'``, ``'theor'``,
  ``'varia'``, each mapping to a ``list[float]`` of length ``win_size``.
- Output: a ``list[float]`` (or a single ``float``) of fixed dimensionality
  for a given window size.

**Registration**::

    from fuel_leak_detection_ml import register_characteristic

    def entropy_variation(window):
        \"\"\"Shannon entropy of discretised variation values.\"\"\"
        import numpy as np
        v = np.array(window['varia'])
        hist, _ = np.histogram(v, bins=5, density=True)
        hist = hist[hist > 0]
        return [float(-np.sum(hist * np.log2(hist)))]

    register_characteristic('entropy_variation', entropy_variation)

After registration, the feature is available throughout the pipeline::

    splits = train_test_splits('sequences.pkl', 'constant', 'entropy_variation',
                                win_sizes=[10], random_state=42)

.. note::
   ``register_characteristic`` raises ``ValueError`` if the name is already
   registered. To replace a feature, access the ``characteristics`` dictionary
   directly: ``characteristics['name'] = new_func``.

Custom Models
-------------

Any scikit-learn compatible estimator (implementing ``fit``, ``predict``, and
``predict_proba``) can be used::

    from xgboost import XGBClassifier

    custom_models = {
        'XGBoost': {
            'model': XGBClassifier,
            'grid': {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1],
            },
        },
    }
    train_test_models(custom_models, splits, ...)

The library detects ``random_state`` support via introspection and sets it
automatically for reproducibility.

Combining with Default Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

::

    from fuel_leak_detection_ml import model_data, ThresholdDetector

    all_models = {
        **model_data,                                             # 7 default ML models
        'Threshold': {'model': ThresholdDetector, 'grid': {}},   # non-ML baseline
        'XGBoost': {'model': XGBClassifier, 'grid': {...}},      # custom model
    }

Custom Scoring Metrics
----------------------

The ``scoring`` parameter in ``training()`` and ``train_test_models()`` accepts
any string recognised by scikit-learn's scoring API:

- ``'roc_auc'`` (default): Area under the ROC curve.
- ``'f1'``: F1 score (harmonic mean of precision and recall).
- ``'accuracy'``: Overall classification accuracy.
- ``'average_precision'``: Area under the precision-recall curve (recommended
  for imbalanced datasets).

Custom scorers can also be passed via ``sklearn.metrics.make_scorer``.
