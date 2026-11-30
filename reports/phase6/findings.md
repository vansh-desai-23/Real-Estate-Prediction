# Phase 6 findings

The evaluation covers 36 models on two holdouts, 48 ablations, winner TreeSHAP and prediction intervals. Original-run predictions support independent metric verification but are not included in the repository. Included evidence comprises [evaluation JSON](evaluate.json), [holdout metrics](heldout_metrics.csv), and the summary CSVs linked below. See the [analysis input reference](../../docs/guides/ANALYSIS_INPUTS.md) for reproduction requirements.

## Frozen model performance

The selected raw-price original-feature XGBoost remains fixed. Test scores are descriptive and must not be used to replace it.

| Holdout | Rows | MAE | RMSE | R² | Mean signed error |
|---|---:|---:|---:|---:|---:|
| test | 120,814 | £70,492 | £188,831 | 0.808 | £-35,075 |
| geographic | 6,095 | £102,257 | £186,640 | 0.648 | £-69,769 |

Negative signed errors mean underprediction. Temporal MAE increases from £54,646 on 2021 validation to £70,492 in 2022–2023. Unseen districts are harder still. These results identify temporal and geographic generalization limits. Year, county, property-type and training-price-band slices for every model remain in the included [evaluation JSON](evaluate.json); cells below 30 rows are omitted.

## A: group ablations

Each family uses its selected original-feature target and fixed hyperparameters on the same 50,000 training and 20,000 validation rows. Entries are changes in MAE versus the same sampled full-feature fit; negative changes indicate improvement. Removing a group is not a causal experiment and remaining groups can contain proxies.

| Family | Location removed | Property removed | EPC removed | History removed | Time removed |
|---|---:|---:|---:|---:|---:|
| ridge | £+3,782 | £+9,622 | £+3,492 | £+21,580 | £+217 |
| tree | £+3,251 | £+21,365 | £-655 | £+9,154 | £-150 |
| forest | £+5,243 | £+14,369 | £+95 | £+7,650 | £+663 |
| adaboost | £+2,466 | £+8,594 | £+2,756 | £+15,116 | £-64 |
| gradient_boosting | £+4,393 | £+12,895 | £+238 | £+9,407 | £-118 |
| xgboost | £+7,207 | £+10,431 | £+1,413 | £+5,045 | £+966 |
| lightgbm | £+6,847 | £+8,551 | £+908 | £+3,434 | £+682 |
| catboost | £+5,578 | £+9,651 | £+748 | £+5,445 | £-197 |

PCA comparisons are in the Phase 5 benchmark: all 16 selected PCA pipelines worsen validation MAE. The completed explicit feature-selection follow-up is summarized below.

## C: efficiency

Use reports/phase5/benchmark.csv for training seconds, model bytes, validation inference latency and scores across all 36 pipelines. heldout_metrics.csv adds inference timing on fixed future splits. PCA preprocessing is shared; serialized PCA pipelines include the transform. These are observed single-run timings, not repeated hardware-controlled benchmarks. Ablation fit_seconds also includes its validation prediction, so do not label that field pure fit time.

## F: winner explanations

Grouped permutation increases in validation MAE (mean of three permutations):

- location: £29,487
- property: £82,672
- epc: £14,692
- history: £63,541
- time: £61

Largest mean absolute native TreeSHAP values (GBP; validation sample):

- prior_log_price: 75,436
- epc_total_floor_area: 64,213
- latitude: 18,263
- epc_lighting_cost_potential: 16,138
- propertytype=d: 15,141
- county_frequency: 14,286
- towncity_frequency: 10,784
- time_years: 8,890
- longitude: 8,066
- prior_count: 7,623

Property characteristics, historical prices and location strongly influence this model. Permutation of correlated groups and SHAP attribution are associational. Four partial-dependence curves use encoded units and may create unrealistic combinations. Winner-specific explanations complement the cross-model comparison below. Numeric-noise sensitivity is recorded in the original-run `explain.json` (not distributed); missingness and estimator-window sensitivities are covered in the completed follow-up below.

## Intervals and UI decision

2022 temporal sales (70,731) calibrate a nominal 90% interval with radius £136,468; lower bounds are clipped at zero. 2022 is therefore not an untouched interval evaluation period. On 2023 temporal sales coverage is 88.54%; on unseen-district sales it is 79.36%. High-price coverage drops to 56.81% and 28.88%, respectively. Average interval widths are approximately £269,293 and £271,509.

The observed coverage does not support guaranteed 90% intervals, particularly under geographic shift and for luxury properties. Below/above-interval flags only compare observed historical prices with model predictions; they do not establish bargains or investment value. The project uses regression rather than classification.

## Feature-selection and robustness analysis

Twelve feature-selection and robustness fits compare three representative model families. Source-block selection increases MAE by £2,035 for Ridge, £658 for Forest and £1,157 for XGBoost. Equal-sized recent-window training improves Forest by £2,418 and XGBoost by £307 but worsens Ridge by £642. Half-sized samples increase error in all three families. Existing full-period preprocessing/history remain fixed; these are estimator-window sensitivities rather than recent-only pipeline rebuilds.

Randomly masking 10%/30% of observed numeric EPC cells increased validation MAE by £8,528/£26,651 for Ridge, £4,773/£14,343 for Forest, and £4,059/£13,152 for XGBoost (means across three seeds). These synthetic MCAR tests do not cover all real missingness mechanisms. See the included [follow-up findings](followup_findings.md). Complete per-fit JSON outputs belong to the original local run and are not distributed.

Group permutation explanations and two PDP curves cover 16 saved pipelines: eight families, original and PCA representations, each using the target previously selected on validation. The comparison uses one shared 300-row validation sample and three common permutation seeds. Original-input perturbations pass through each saved PCA transform. The outputs contain 16 pipeline records, 240 permutation trials and 32 eight-point PDP curves. Existing winner TreeSHAP complements these comparisons. Most original tree ensembles rely most on the property group in this diagnostic; Ridge and AdaBoost rely most on history. See the included [cross-model explanations](cross_model_explanations.md). The selected model remains fixed throughout explanation analysis.

The planned Phase 6 analyses A, C and F, sensitivity checks and interval evaluation are complete within the documented sampled design. Final interpretation retains the substantial temporal/geographic bias and interval undercoverage; completion does not mean those limitations disappeared. Phase 7 provides presentation figures and the functional Streamlit interface. 

## Price-percentile error analysis

The frozen raw-price XGBoost model is evaluated on the bottom and top 5% of actual sale prices independently within each 2022–2023 holdout. Linear quantiles define inclusive cutoffs; all price ties remain eligible. This is a descriptive error slice and does not affect model selection.

| Holdout | Group | Cutoff (£) | Sales | MAE (£) |
|---|---|---:|---:|---:|
| test | Bottom 5% | 105,000 | 6,386 | 31,486 |
| test | Top 5% | 835,000 | 6,074 | 360,129 |
| geographic | Bottom 5% | 107,350 | 305 | 57,337 |
| geographic | Top 5% | 840,150 | 305 | 534,895 |

The high-price tails show substantially greater absolute error than the low-price tails. These 5th/95th-percentile cutoffs differ from the training-defined decile bands in the interval analysis.

## Saved-output evaluation slices

Independent recomputation confirms all four bottom/top 5% rows in `price_percentile_errors.csv`, using original per-sale predictions and inclusive quantile thresholds. These holdout-specific tails differ from the training-defined bands used for interval coverage.

The temporal test contains 34,166 sales from 33,880 previously seen property groups (MAE £69,891) and 86,648 sales from 85,827 previously unseen groups (MAE £70,728). Membership comes from a transaction-ID join to the original Phase 4 features. This is a descriptive slice, not a retrained model.

For 2023 temporal sales, 3,780 observed prices exceed the calibrated upper bound and 1,958 fall below the lower bound. In unseen districts the counts are 442 and 88. `unusual_sale_examples.csv` contains four deterministic anonymous examples from the saved interval arrays; `unusual_sale_counts.csv` records the complete counts. These are model-residual flags, not evidence of market mispricing.
