# Paper reproduction

`make_article_figures.py` regenerates every result in the SoftwareX article
(the results table and the three figures) from synthetic data with a fixed
random seed. It needs only this library and its dependencies:

```bash
pip install -e ..    # or: pip install fuel-leak-detection-ml
python make_article_figures.py
```

Outputs (`model_comparison_data.json`, `model_comparison_table.tex`, and the
figure PDFs) are written next to the script and are git-ignored here; the
copies used in the published article live in the article's source repository.
The run takes roughly 10 minutes (sequential grid search over all models).

Exact metric values depend on the installed scikit-learn version; the version
used for the published numbers is recorded in the `meta` block of the
generated JSON.
