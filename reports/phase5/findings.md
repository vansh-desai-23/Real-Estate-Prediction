# Phase 5 benchmark

The benchmark contains 36 final fits: 20 original-feature and 16 PCA variants, using 699,926 training and 87,487 validation rows.


Selection uses 2021 validation MAE. Frozen winner: `train/original/xgboost-raw-0`, recorded with model SHA-256 in the experiment frozen.json. The temporal and geographic results are in the [Phase 6 findings](../phase6/findings.md).

| Model | Target | Representation | MAE (£) | RMSE (£) | R² | Fit minutes |
|---|---|---|---:|---:|---:|---:|
| xgboost | raw | original | 54,646 | 143,356 | 0.8206 | 1.23 |
| lightgbm | log | original | 55,329 | 152,742 | 0.7963 | 0.69 |
| xgboost | log | original | 56,497 | 152,396 | 0.7972 | 1.05 |
| forest | raw | original | 57,177 | 156,524 | 0.7861 | 27.40 |
| lightgbm | raw | original | 57,582 | 149,268 | 0.8055 | 0.61 |
| catboost | log | original | 58,049 | 162,749 | 0.7687 | 1.05 |
| forest | log | original | 58,612 | 152,228 | 0.7977 | 27.75 |
| catboost | raw | original | 59,487 | 145,350 | 0.8155 | 0.95 |
| gradient_boosting | log | original | 62,888 | 166,175 | 0.7589 | 25.45 |
| gradient_boosting | raw | original | 65,370 | 172,192 | 0.7411 | 24.80 |
| ridge | log | original | 67,697 | 169,410 | 0.7494 | 0.04 |
| tree | raw | original | 67,988 | 177,325 | 0.7255 | 0.57 |
| tree | log | original | 68,390 | 172,318 | 0.7407 | 0.56 |
| xgboost | log | pca | 73,710 | 188,601 | 0.6894 | 1.53 |
| lightgbm | log | pca | 74,832 | 192,345 | 0.6770 | 1.57 |
| xgboost | raw | pca | 75,238 | 182,932 | 0.7078 | 1.46 |
| catboost | log | pca | 76,547 | 196,758 | 0.6620 | 1.35 |
| ridge | log | pca | 76,994 | 187,750 | 0.6922 | 0.12 |
| lightgbm | raw | pca | 79,028 | 185,395 | 0.6999 | 1.17 |
| adaboost | log | original | 80,177 | 183,362 | 0.7064 | 35.47 |
| catboost | raw | pca | 81,303 | 188,390 | 0.6901 | 1.30 |
| forest | raw | pca | 83,359 | 203,645 | 0.6379 | 72.63 |
| adaboost | raw | original | 84,299 | 176,685 | 0.7274 | 35.90 |
| ridge | raw | original | 85,790 | 222,314 | 0.5685 | 0.05 |
| gradient_boosting | log | pca | 86,082 | 219,020 | 0.5812 | 65.80 |
| forest | log | pca | 86,210 | 221,904 | 0.5701 | 70.69 |
| ridge | raw | pca | 92,765 | 234,680 | 0.5191 | 0.14 |
| gradient_boosting | raw | pca | 95,135 | 238,044 | 0.5053 | 62.78 |
| tree | raw | pca | 109,561 | 244,471 | 0.4782 | 1.99 |
| ols | log | original | 110,416 | 268,764 | 0.3693 | 0.01 |
| ols | raw | original | 112,808 | 258,093 | 0.4184 | 0.01 |
| adaboost | log | pca | 116,342 | 261,984 | 0.4007 | 62.92 |
| tree | log | pca | 123,443 | 273,925 | 0.3449 | 1.21 |
| adaboost | raw | pca | 133,702 | 252,783 | 0.4421 | 60.26 |
| neighbourhood | raw | original | 140,308 | 304,840 | 0.1887 | 0.00 |
| median | raw | original | 176,738 | 364,082 | -0.1573 | 0.00 |

PCA retains 120 components from 292 encoded columns, explaining 95.09% of scaled training variance. The 90%/99% thresholds require 101/153 components. Shared PCA fitting takes 15.47 seconds.

PCA worsens validation MAE in 16 of 16 matched model/target comparisons. Comparisons use separately tuned settings, so these measure the selected pipelines rather than an isolated fixed-hyperparameter PCA effect. Retain original features for the selected model.

Winner: raw-target XGBoost, 400 trees, depth 8, learning rate 0.05, subsample/column fraction 0.8, L2 regularization 5. Validation median APE is 11.65%; model size is about 1.95 MiB. Fit time is 74.06 seconds and batch prediction time 0.373 seconds on the validation set. Batch throughput is not a guarantee of interactive request latency.

Limitations: 2021 validation is reused for tuning and selection; results are not independent test estimates. Log predictions use direct exponentiation without smearing. AdaBoost and Gradient Boosting cover the boosting methods identified in the team’s written course confirmation; XGBoost, LightGBM and CatBoost extend the benchmark. Ridge satisfies the Ridge/Lasso baseline choice; Lasso is outside the benchmark scope.

The [project README](../../README.md) describes the bundled inputs and reproduction requirements; the [benchmark runner](../../scripts/phase5.py) contains the training commands. Full training requires the original Phase 4 data, which is excluded from the upload package.
