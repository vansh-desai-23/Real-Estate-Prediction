# Analysis commands and required inputs

## Available after cloning with Git LFS

The repository includes website runtime data, nine fitted models, preprocessing, report figures, aggregate CSVs and `reports/phase6/evaluate.json`. It supports website inference without training.

- Launch: follow the [README](../../README.md#clone-and-run-the-website).
- Rebuild the report: install `requirements.txt` and `requirements-report.txt`, then run `.venv/bin/python scripts/build_submission_report.py`.
- Inspect performance: [benchmark](../../reports/phase5/benchmark.csv), [holdout metrics](../../reports/phase6/heldout_metrics.csv), [evaluation JSON](../../reports/phase6/evaluate.json), [price-tail summary](../../reports/phase6/price_percentile_errors.csv), [seen-property errors](../../reports/phase6/seen_property_errors.csv), [unusual-sale counts](../../reports/phase6/unusual_sale_counts.csv), and [examples](../../reports/phase6/unusual_sale_examples.csv).
- Website state regression tests run with `.venv/bin/python -m unittest discover -s tests -p test_estimate_state.py` using the included runtime assets.
- The full `tests/` suite also contains pipeline integration tests and is intended for the full local project. A website-only clone is not expected to satisfy tests that explicitly inspect original `data/` and `runs/` paths.

## Full-pipeline commands

These commands require locally restored or regenerated experiment files. They do not run from website artifacts alone. `runs/`, training `data/`, raw bundles and execution logs are not distributed. Original-run paths recorded in JSON provenance describe where evidence was generated; they are not downloadable files.

### Price-tail errors

```bash
.venv/bin/python scripts/price_percentile_errors.py \
  --run runs/phase6/YOUR_ANALYSIS_ID \
  --output /tmp/price_percentile_errors.csv
```

Required files inside the supplied Phase 6 directory:

- `train_original_xgboost-raw-0_test.npz`
- `train_original_xgboost-raw-0_geographic.npz`

Each file must contain equal-length finite `actual` and `predicted` arrays in GBP. Phase 6's `evaluate` stage generates these arrays. For another evaluated model, pass `--job` with its filename prefix. This calculation is quick and does not fit models. Omitting `--output` replaces the checked-in summary, so use a temporary output when checking reproduction.

### Saved-output evidence

```bash
.venv/bin/python scripts/submission_evidence.py \
  --project-root . --output-root . --run runs/phase6/YOUR_ANALYSIS_ID
```

Required inputs:

- Both prediction NPZ files listed above.
- `explain.json`, `intervals_test.npz` and `intervals_geographic.npz` in the supplied Phase 6 directory.
- `data/phase4/features.parquet` in the project root, including original training membership.
- `website_files/data/features.parquet` in the output root.

This recomputes summaries and figures from existing outputs, without model fitting. It writes into the output root's `reports/phase6/`. Preserve the original report summaries when experimenting with a new run.

### Cross-model explanations

```bash
.venv/bin/python scripts/phase6_explain_models.py --run runs/phase5/YOUR_RUN_ID
```

Required inputs are `frozen.json`, all final `train/*/*/complete.json` records and their `model.joblib` bundles in the Phase 5 run, plus `data/phase4/validation/X.npy`, `y.npy` and `reports/phase4/feature_manifest.json`. The script loads saved original and PCA pipelines, checks the frozen model hash and computes permutation/PDP explanations. It does not fit models, but repeated prediction across 16 pipelines can take substantial time. The nine website model copies do not replace the full benchmark matrix.

### Processing, training and follow-up analyses

See the [README reproduction sequence](../../README.md#optional-full-pipeline-reproduction), [training guide](PHASE5_RUN.md) and [evaluation guide](PHASE6_RUN.md). These need the raw bundles, processed training inputs and generated experiment outputs. Ablation and feature-selection runs fit models and can take hours.

The included findings summarize completed original analyses. The original `explain.json`, per-fit follow-up JSONs and run logs are not supplied; their absence does not prevent website use or rebuilding the canonical report from the included summaries.
