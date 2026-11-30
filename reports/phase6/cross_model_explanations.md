# Cross-model explanations

Shared 300-row 2021 validation sample, three identical permutation seeds. Each family/representation uses its previously validation-selected target; 16 saved pipelines, no retraining. Perturbations occur in original encoded input space before any PCA transform.

| Pipeline | Target | Location ΔMAE | Property ΔMAE | EPC ΔMAE | History ΔMAE | Time ΔMAE |
|---|---|---:|---:|---:|---:|---:|
| train/original/ridge-log-0 | log | £7,729 | £57,685 | £23,772 | £65,178 | £138 |
| train/pca/ridge-log-0 | log | £45,778 | £45,444 | £34,005 | £23,567 | £243 |
| train/original/tree-raw-0 | raw | £19,181 | £96,514 | £8,894 | £85,310 | £0 |
| train/pca/tree-raw-0 | raw | £14,387 | £24,896 | £30,069 | £11,591 | £-6,827 |
| train/original/forest-raw-0 | raw | £18,493 | £92,099 | £9,237 | £80,985 | £101 |
| train/pca/forest-raw-0 | raw | £25,967 | £38,823 | £39,491 | £12,927 | £-783 |
| train/original/adaboost-log-0 | log | £5,928 | £59,697 | £7,878 | £78,583 | £-159 |
| train/pca/adaboost-log-0 | log | £14,333 | £26,186 | £29,100 | £11,189 | £33 |
| train/original/gradient_boosting-log-0 | log | £22,148 | £76,492 | £15,154 | £70,943 | £-34 |
| train/pca/gradient_boosting-log-0 | log | £30,002 | £36,527 | £34,560 | £16,899 | £967 |
| train/original/xgboost-raw-0 | raw | £31,582 | £83,293 | £20,043 | £66,298 | £444 |
| train/pca/xgboost-log-0 | log | £39,757 | £44,925 | £43,385 | £20,892 | £61 |
| train/original/lightgbm-log-0 | log | £28,131 | £86,632 | £14,699 | £64,899 | £380 |
| train/pca/lightgbm-log-0 | log | £41,644 | £44,971 | £43,218 | £21,226 | £441 |
| train/original/catboost-log-0 | log | £30,164 | £78,041 | £19,535 | £63,341 | £198 |
| train/pca/catboost-log-0 | log | £40,169 | £41,265 | £40,814 | £21,128 | £-627 |

Group permutation and two PDP curves per pipeline complement the existing winner TreeSHAP and four winner PDP curves. Higher permutation loss indicates greater reliance on the group. Values are model associations, not causal effects; correlated groups can substitute for one another. Jointly shuffling groups preserves within-group dependence but can break relationships between groups. PDP grids use encoded units and can form implausible feature combinations. Three permutation deviations are not confidence intervals. The shared small sample is diagnostic, not a replacement for full validation rankings. No final-test labels are used and the frozen model remains unchanged.

## Winner plots

`winner_shap.png` displays the ten largest mean absolute TreeSHAP values from the saved 1,000-record winner analysis. `floor_area_pdp.png` displays its saved floor-area curve in square metres, decoded using area = encoded value × 44.054238158257164 + 85. The mean prediction rises from £246,732 at 47.2 m² to £479,899 at 175.0 m² across all ten points, without a sustained plateau. The grid does not establish behaviour outside this range. Holding related inputs and missing indicators fixed can create implausible combinations; the curve describes associations, not causal effects. The corresponding CSV files preserve the plotted values.
