# Reproduce the article (version 1.1.0)

From a source checkout/archive using Python 3.12:

```sh
python -m pip install -r requirements-reproduction.txt
python -m pip install .
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper/make_article_figures.py
```

Outputs are written beside the script. The article uses five synthetic tanks,
four for training and inner tank-grouped CV and one held-out tank. The seed is
42, the feature/window is variation/14, and the MALE false-alarm penalty is
fixed at 282.8. No private inventory records are used. The JSON records
partitions, dependency versions, per-sequence metrics and selected parameters.
The complete article bundle includes LaTeX and a graphical-abstract generator.
Exact repetition is checked in the locked environment; other versions can differ.
Convergence warnings are preserved in run logs; they must be inspected.
The script is supplied in the source archive, not installed by the wheel.
