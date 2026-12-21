# Version 1.1.0: evaluation and persistence changes

Splits now contain **raw features**, not globally standardised data. Slot 3 of the eight-element tuple remains a column adapter but no longer fits a scaler. Training wraps each estimator in a fitted `Pipeline(StandardScaler, model)`, inside grouped cross-validation. Saved models are pipelines; retrain models from older releases. Do not apply a separate scaler to new inputs.

Use `load_model(experiment_path, win_size, model_name)` to load a trusted pipeline and metadata. Supply new features from the same characteristic/window to `pipeline.predict(features)`. For feature importance inspect `pipeline.named_steps['model']`; coefficient units then refer to standardised features.

`test_model(path, size, name)` reuses archived raw test arrays and the original MALE penalty. `fuel-leak-detect evaluate --model-path results/experiment_1 --model-name NB --win-size 14` prints JSON. It deliberately accepts no sequence file or seed: it never rebuilds the split. This is reevaluation of the archived test, not a claim of new independent validation.

`train_test_splits(..., split_by='tank')` holds out entire tanks and groups inner CV by tank. Regenerate old sequence files to add tank IDs. At least three tanks are required. The default `split_by='pair'` keeps twins together but overlapping offsets may share days. Explicit seeds make a window's split independent of the list/order of requested window sizes.

For CSV/Excel, provide `station_column` and `date_column` where available. Without dates, ordered consecutive daily rows are a user precondition. Repeated tank IDs across files require station IDs or explicit `assume_same_tanks=True`. Do not concatenate different stations with local IDs. Do not drop interior days before daily sequence analysis; split into continuous segments or impute appropriately. Interpolation can use future information and must be designed separately for online applications.

`diff_variation` requires window >=2. Bind `make_filtered_agr_variation(first_day=10)` for window 14; the registered default uses first_day=28 and is intended for direct longer reference/test windows, not the usual small sliding windows. Nonfinite data/features are rejected.

MALE is an equivalent cost per window, including false-alarm penalties, not actual accumulated spillage. Fix the penalty for comparisons across test sets. `compliance_days` and `train_accepted` are research diagnostics, not regulatory certificates. Statistical tests require independent sampling units: twins/overlapping windows and repeated splits do not create new independent datasets.
