"""Default model configurations for grid search hyperparameter tuning.

Includes 9 classifiers: 7 classical ML models, 2 gradient boosting variants.
Where supported, ``class_weight='balanced'`` is included as a grid option to
handle class imbalance (common in leak detection, where no-leak windows
greatly outnumber leak windows).
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

model_data = {
    'Naive Bayes': {
        'model': GaussianNB,
        'grid': {},
    },
    'Logistic Regression': {
        'model': LogisticRegression,
        'grid': [
            {'C': np.logspace(-3, 3, 7), 'penalty': ['l1', 'l2'], 'solver': ['liblinear'],
             'class_weight': [None, 'balanced']},
            {'C': np.logspace(-3, 3, 7), 'penalty': ['l2'], 'solver': ['lbfgs'],
             'class_weight': [None, 'balanced']},
        ],
    },
    'Support Vector Machine': {
        'model': SVC,
        'grid': {
            # NB: coef0 is intentionally absent -- scikit-learn ignores it
            # for the RBF kernel, so including it only duplicates fit cost.
            'C': np.logspace(-3, 4, 10),
            'kernel': ['rbf'],
            'probability': [True],
            'class_weight': [None, 'balanced'],
        },
    },
    'Decision Tree': {
        'model': DecisionTreeClassifier,
        'grid': [
            {'max_depth': [None, 3, 4, 5, 10],
             'min_samples_leaf': [1, 2, 3, 4, 5, 8, 10, 15],
             'class_weight': [None, 'balanced']},
        ],
    },
    'K Nearest Neighbors': {
        'model': KNeighborsClassifier,
        'grid': {'n_neighbors': [1, 2, 5, 10]},
    },
    'Random Forest': {
        'model': RandomForestClassifier,
        'grid': {
            'n_estimators': [5, 10, 20, 50, 100],
            'max_depth': [1, 2, 3, 4],
            'min_samples_leaf': [1, 2, 5],
            'class_weight': [None, 'balanced'],
        },
    },
    'Multi Layer Perceptron': {
        'model': MLPClassifier,
        'grid': [
            {
                'hidden_layer_sizes': [(3,), (5,), (10,)],
                'solver': ['lbfgs', 'adam'],
                'alpha': [0.0001, 0.001, 0.01, 0.1],
            },
        ],
    },
    'Gradient Boosting': {
        'model': GradientBoostingClassifier,
        'grid': {
            'n_estimators': [50, 100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1],
            'min_samples_leaf': [1, 5],
        },
    },
    'Hist Gradient Boosting': {
        'model': HistGradientBoostingClassifier,
        'grid': {
            'max_iter': [100, 200],
            'max_depth': [3, 5, 7],
            'learning_rate': [0.01, 0.1],
            'min_samples_leaf': [1, 5, 20],
            'class_weight': [None, 'balanced'],
        },
    },
}
