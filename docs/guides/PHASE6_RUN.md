# Phase 6 evaluation and analysis

The completed evaluation covers 36 model pipelines on both holdouts, 48 feature-group ablation fits, winner explanations and interval calibration. See the [Phase 6 findings](../../reports/phase6/findings.md) and [holdout table](../../reports/phase6/heldout_metrics.csv) for the results.

## Main run

Use the existing project environment, Phase 4 inputs and the frozen Phase 5 experiment. The `all` command runs the stages in order from the project root.

```bash
.venv/bin/python scripts/phase6.py all
```

For individual runs, start with `evaluate`, then run `ablate`, `explain`, `uncertainty` and `report` in order.

| Stage | Output |
|---|---|
| `evaluate` | Metrics and compressed predictions for the 2022 to 2023 temporal and unseen-district holdouts. Results include year, county, property-type and training-defined price bands with at least 30 sales. |
| `ablate` | One full-feature fit and five group-removal fits per model family. Each uses 50,000 training rows and 20,000 validation rows, with the original-feature model's validation-selected target and fixed settings. This stage can take hours. |
| `explain` | Group permutation importance, native XGBoost TreeSHAP, partial dependence and numeric noise checks for the frozen winner on 1,000 validation rows. The partial-dependence grids use encoded units. |
| `uncertainty` | A nominal 90% split-conformal range calibrated on 2022 temporal residuals, with coverage and widths measured separately on 2023 sales. The flags identify large historical residuals. |
| `report` | A summary of stage completion. The [Phase 5 benchmark](../../reports/phase5/benchmark.csv) supplies model fit times, validation inference times and sizes for the efficiency comparison. |

Outputs go to `runs/phase6/<identity>/`. Completed jobs are reused when arguments match. Interrupted individual jobs restart, and a lock prevents concurrent writes. Default settings use a 50,000-row ablation training sample and two threads. `--sample 25000 --threads 2` is an example alternate configuration. Keep settings consistent across stages. The experiment identity incorporates the code, frozen selection, sample size and thread count. If dependencies change, use a separate experiment to avoid reusing prior checkpoints.

## Feature selection and robustness

```bash
.venv/bin/python scripts/phase6_followup.py
```

The follow-up fits 12 configurations across Ridge, random forest and XGBoost on the 2021 validation split. The comparisons use all features, a training-only correlation filter, an equal-sized 2018 to 2020 training sample and a half-sized full-period sample. The full-feature fits also simulate 10% and 30% random numeric EPC missingness with three seeds. The original preprocessing remains fixed in the training-window comparison.

Defaults use 50,000 training rows, 20,000 validation rows and two threads. `--rows 25000` creates a separate smaller run. Outputs and resumable per-experiment JSON files are written under `runs/phase6_followup/<identity>/`. The run identity includes dependency versions and input metadata. See the [follow-up results](../../reports/phase6/followup_findings.md).

The [cross-model explanation results](../../reports/phase6/cross_model_explanations.md) cover 16 saved pipelines with shared validation inputs and permutation seeds. The main `explain` stage covers the frozen winner. Holdout results are used to evaluate generalization, with the winner fixed from Phase 5.

## Reproducing supplementary outputs

The website runtime assets do not contain the full training/evaluation run. See the [analysis input reference](ANALYSIS_INPUTS.md) for exact files, configurable run paths and commands for price tails, saved-output evidence and cross-model explanations.
