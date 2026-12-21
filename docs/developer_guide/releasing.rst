Releasing
=========

This chapter describes how to create a new release of the library.

Version Numbering
-----------------

The library follows `Semantic Versioning <https://semver.org/>`_:

- **MAJOR**: Breaking API changes.
- **MINOR**: New features, backwards-compatible.
- **PATCH**: Bug fixes, backwards-compatible.

The version is defined in two places (keep them in sync):

- ``pyproject.toml``: ``version = "X.Y.Z"``
- ``src/fuel_leak_detection_ml/__init__.py``: ``__version__ = "X.Y.Z"``

Pre-Release Checklist
---------------------

1. All tests pass on Python 3.9, 3.10, 3.11, 3.12::

       pytest tests/ -v

2. Coverage is acceptable::

       pytest tests/ --cov=fuel_leak_detection_ml

3. Sphinx documentation builds without errors::

       sphinx-build -b html docs docs/_build/html

4. The example pipeline runs successfully::

       python examples/full_pipeline.py

5. The CLI works::

       fuel-leak-detect --help
       fuel-leak-detect train --help

6. The package builds::

       python -m build

Creating a Release
------------------

1. Update version numbers in ``pyproject.toml`` and ``__init__.py``.
2. Update ``CITATION.cff`` with the new version and date.
3. Commit: ``git commit -m "Release vX.Y.Z"``
4. Tag: ``git tag vX.Y.Z``
5. Push: ``git push origin main --tags``

The GitHub Actions workflow ``publish.yml`` will automatically build and
upload to PyPI when a GitHub Release is created from the tag.

Zenodo DOI
----------

The repository should be connected to `Zenodo <https://zenodo.org>`_ for
automatic DOI generation on each release:

1. Go to https://zenodo.org/account/settings/github/
2. Enable the repository.
3. Create a GitHub Release -- Zenodo will mint a DOI automatically.
4. Update ``CITATION.cff`` with the Zenodo DOI.
