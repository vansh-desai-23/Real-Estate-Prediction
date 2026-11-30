# Phase 5 model benchmarking

The completed benchmark contains 36 final fits on 699,926 training rows and 87,487 validation rows. The frozen winner is `train/original/xgboost-raw-0`, selected by 2021 validation MAE. See the [benchmark table](../../reports/phase5/benchmark.csv) and [findings](../../reports/phase5/findings.md). Phase 6 reports the [held-out results](../../reports/phase6/findings.md).

## Setup and training

Run from the project root with the Phase 4 data and a virtual environment at `.venv`.

```bash
.venv/bin/python -m pip install -r requirements-phase5.txt
.venv/bin/python scripts/phase5.py check
.venv/bin/python scripts/phase5.py pilot
.venv/bin/python scripts/phase5.py tune
.venv/bin/python scripts/phase5.py train
```

Run these steps in order. The pilot uses 5,000 training rows and 2,000 validation rows to check the setup, including XGBoost, LightGBM and CatBoost. It caps applicable tree and boosting models at 20 estimators. Tuning uses common samples of 50,000 training and 20,000 validation rows and three configurations per nontrivial model. Final training uses the full frozen splits and takes several hours under the default configuration.

The matrix covers the global and historical neighbourhood medians, simple ordinary least squares, Ridge, decision tree, random forest, AdaBoost, gradient boosting, XGBoost, LightGBM and CatBoost. Models are compared on raw and log prices where applicable. Ridge and the tree-based models use both original and PCA features. The two median baselines use raw prices, and the simple linear model keeps its core features in both target variants.

## Monitoring and resuming

```bash
.venv/bin/python scripts/phase5.py status
.venv/bin/python -m unittest discover -s tests -p 'test_phase5.py' -v
```

Each experiment writes its log, leaderboard, PCA variance report, environment metadata and per-job state under `runs/phase5/`. Completed jobs include the model, validation predictions, metrics, settings and timings. Failed jobs have an `error.txt` file. A failed model job lets independent jobs continue, then causes the stage to exit unsuccessfully. A shared setup failure stops the stage immediately.

To resume after Ctrl+C or a failure, repeat the same command with the same configuration. Completed jobs and completed PCA work are reused. An interrupted model fit restarts from the beginning. A process lock prevents concurrent writers to one experiment. Status checks can run during training.

## Freezing and evaluating

Review the validation leaderboard after all final fits complete. Freeze the lowest-MAE completed model and evaluate it on 2022 and 2023 temporal and geographic holdouts.

```bash
.venv/bin/python scripts/phase5.py freeze
.venv/bin/python scripts/phase5.py evaluate
```

To select a specific model in a fresh experiment, pass its exact leaderboard `job` value to `freeze --job`. The runner hashes the frozen model and requires the freeze before evaluation. Metrics and predictions go to `evaluation/`. A repeated evaluation returns the completed result. See the [Phase 6 guide](PHASE6_RUN.md) for evaluation of the full benchmark matrix.

## Settings and interpretation

- Defaults in `phase5_config.json` use two CPU threads, a 4 GiB planning estimate for working arrays and 5,000-row prediction and PCA batches. Model internals can consume additional memory.
- To test a smaller matrix, adjust `models`, `targets` or `representations` in a copy of the config and pass `--config path/to/config.json` consistently. Configuration, code, dependency versions and input metadata determine experiment identity. File size and modification time identify large inputs alongside the feature manifest.
- Phase 4 preprocessing is fitted on 2011 to 2020. The 2021 split is reused for tuning and selection. PCA scales each stage's training rows, drops constant columns and reports component counts at 90%, 95% and 99% variance. The default threshold is 95%.
- Searches use fixed estimator counts. Log predictions are exponentiated directly. The runner rejects nonfinite predictions, counts nonpositive predictions and reports log RMSE when defined.
- The neighbourhood baseline uses earlier training sales and a past-only global fallback, with Phase 4's assumed 90-day availability lag. Simple OLS uses area, rooms, coordinates, time, property type and tenure.
- Inference timings cover batches, including array access and PCA projection where applicable. Saved PCA model sizes include the transform. The shared PCA fitting time is recorded separately.
