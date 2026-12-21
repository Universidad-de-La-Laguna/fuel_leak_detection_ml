# Configuration file for the Sphinx documentation builder.

project = 'Fuel Leak Detection ML'
copyright = '2025-2026, Universidad de La Laguna'
author = 'R. Arnay, J. Hernández Aceituno, M. Sigut Saavedra, S. Alayón Miranda, P.A. Toledo Delgado'
release = '1.1.0'

extensions = [
    'sphinx.ext.autodoc',
    'sphinx.ext.napoleon',
    'sphinx.ext.viewcode',
    'sphinx.ext.intersphinx',
]

# Napoleon settings (Google/NumPy style docstrings)
napoleon_google_docstring = True
napoleon_numpy_docstring = True

# Autodoc settings
autodoc_member_order = 'bysource'
autodoc_typehints = 'description'

# Intersphinx mapping
intersphinx_mapping = {
    'python': ('https://docs.python.org/3', None),
    'numpy': ('https://numpy.org/doc/stable/', None),
    'sklearn': ('https://scikit-learn.org/stable/', None),
    'pandas': ('https://pandas.pydata.org/docs/', None),
}

templates_path = []
exclude_patterns = ['_build']

html_theme = 'sphinx_rtd_theme'
html_static_path = []

# Offline builds for the archived manual do not fetch external inventories.
import os
if os.environ.get("LEAKSENSE_DOCS_OFFLINE"):
    intersphinx_mapping = {}
