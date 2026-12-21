# Contributing to Fuel Leak Detection ML

Thank you for your interest in contributing! This document provides guidelines for contributing to this project.

## Getting Started

1. Fork the repository
2. Clone your fork: `git clone https://github.com/YOUR_USERNAME/fuel_leak_detection_ml.git`
3. Create a virtual environment and install dev dependencies:

```bash
python -m venv venv
source venv/bin/activate  # or venv\Scripts\activate on Windows
pip install -e ".[dev]"
```

## Development Workflow

1. Create a branch for your feature or fix: `git checkout -b feature/my-feature`
2. Make your changes
3. Run the tests: `pytest tests/ -v`
4. Commit and push your changes
5. Open a pull request

## Running Tests

```bash
pytest tests/ -v                    # All tests
pytest tests/ -v --cov              # With coverage
pytest tests/test_features.py -v    # Single module
```

## Code Style

- Follow PEP 8
- Use type hints for all function signatures
- Add docstrings to all public functions (Sphinx `:param:` style)
- Use `logging` instead of `print` for output

## Adding a New Feature Extraction Method

1. Add the function to `src/fuel_leak_detection_ml/features.py`
2. Register it in the `characteristics` dictionary
3. Add tests in `tests/test_features.py`

## Adding a New ML Model

The default models are defined in `src/fuel_leak_detection_ml/models.py`. You can also pass custom models at runtime:

```python
from sklearn.ensemble import GradientBoostingClassifier

custom_models = {
    'Gradient Boosting': {
        'model': GradientBoostingClassifier,
        'grid': {'n_estimators': [50, 100], 'max_depth': [3, 5]},
    }
}
training(seq_file, 'constant', 'variation', custom_models)
```

## Reporting Issues

Please use the [GitHub issue tracker](https://github.com/Universidad-de-La-Laguna/fuel_leak_detection_ml/issues) to report bugs or request features.

When reporting a bug, please include:
- Python version and OS
- Minimal code to reproduce the issue
- Full error traceback
