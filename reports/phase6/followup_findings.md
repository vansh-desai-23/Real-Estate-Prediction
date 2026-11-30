# Phase 6 follow-up results

| Model | Variant | MAE (£) | Delta vs full (£) | Fit seconds |
|---|---|---:|---:|---:|
| ridge | full_features | 68,664 | +0 | 0.2 |
| ridge | selected_features | 70,698 | +2,035 | 0.1 |
| ridge | recent_2018_2020 | 69,306 | +642 | 0.2 |
| ridge | half_sample | 68,958 | +294 | 0.1 |
| forest | full_features | 63,799 | +0 | 88.7 |
| forest | selected_features | 64,456 | +658 | 44.7 |
| forest | recent_2018_2020 | 61,381 | -2,418 | 84.9 |
| forest | half_sample | 65,176 | +1,378 | 31.7 |
| xgboost | full_features | 58,328 | +0 | 7.4 |
| xgboost | selected_features | 59,485 | +1,157 | 4.7 |
| xgboost | recent_2018_2020 | 58,021 | -307 | 7.2 |
| xgboost | half_sample | 61,057 | +2,729 | 4.6 |

Missingness: 10%/30% of observed numeric EPC cells are independently masked using three seeds, with fitted train-median imputation, missing flags and area-per-room dependency propagation. This is a synthetic MCAR stress test, not all real missingness mechanisms. Detailed trial metrics are in complete.json.

Selection: top half of source-feature blocks by maximum absolute training-only target correlation. Category dummy blocks and missing flags remain together. All-feature and selected comparisons share identical training/validation rows and settings. This simple filter can miss nonlinear signals.

Recent window: 2018–2020 versus 2011–2020 at equal sampled row count; half-sample control isolates a smaller sample. Existing 2011–2020 preprocessing and price-history features stay fixed, so this tests estimator training recency, not a fully rebuilt recent-only pipeline.

Only 2021 validation is scored; no final holdout is read or winner replaced. Target/settings are selected with this validation set: these are descriptive sensitivity experiments, not independent generalization estimates. Cross-model explanations cover 16 pipelines; see cross_model_explanations.md.
