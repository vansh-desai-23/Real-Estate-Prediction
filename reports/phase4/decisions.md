# Phase 4 decisions

The output is a reproducible feature dataset, fitted preprocessing, and frozen evaluation splits.

## Population and splits

The modelling population contains standard residential sales during 2011–2023. This removes the earliest low-coverage EPC years and the incomplete 2024 snapshot from the primary experiment. The complete cleaned dataset remains available for reproducibility.

The source population has 9,539,515 sales. A deterministic 10% hash sample of property groups retains 953,044 sales (9.99%). Repeated sales of a sampled property stay in the sample. Seeds are the literal strings `sample-2026`, `geo-2026`, and `probe` in the version-pinned DuckDB pipeline. All years, all four property types, broad price bands, all nine English region codes, and Wales remain represented. Some rare joint county/year/type/price cells are empty, including the obsolete CHESHIRE county label overall. `sampling_coverage.csv` preserves these limitations rather than claiming exact stratification.

| Split | Dates | Rows | Purpose |
|---|---|---|---|
| Train | 2011–2020 | 699,926 | Fit preprocessing and models |
| Validation | 2021 | 87,487 | Model selection and tuning |
| Test | 2022–2023 | 120,814 | Final temporal evaluation |
| Geographic | 2011–2023 | 44,817 | Postcode districts entirely withheld from model fitting |

The primary combined future/unseen-location evaluation uses 6,095 geographic rows from 2022–2023. The complete geographic cohort permits separate diagnostic time slices. The geographic split has no shared property groups with the other splits in this sample. Temporal splits deliberately allow known properties and neighbourhoods. Training shares 27,605 properties with validation and 33,880 with test. See [repeat_overlap.csv](repeat_overlap.csv). Identifiers are retained for this audit and excluded from predictors.

Test labels are excluded from fitting and preprocessing experiments. Earlier project-wide descriptive EDA included these years, so this is a model holdout rather than a claim of complete prior blindness to the data.

## Features and leakage controls

The representation retains 94 input features, which become 292 encoded columns, including numeric missingness indicators and one-hot expansions. Preserve construction-age bands as categories; they do not provide exact construction dates.

The feature pipeline includes valuation year/month, a continuous time trend, month sine/cosine, postcode district/area, valid coordinates, floor area per habitable room, inspection age, historical local log-price/count, and distance to a training-derived district centre. The area/room ratio is available only for areas 10–1,000 m² and 1–30 rooms. These are documented engineering bounds, not row exclusions.

Coordinates are masked when postcode introduction/termination dates conflict with sale month. The distance uses the haversine formula and Earth radius 6,371.0088 km. Its reference is the centroid of valid training-sale postcode coordinates within the district, not an independently sourced city centre or amenity. Additional amenity-distance features would require extra data, so the present pipeline uses the supplied sources.

Historical prices use full eligible training-population sales, excluding geographic holdouts and all validation/test labels. District-month cumulative mean log-price and count are joined only through the month four months before the prediction month. This ensures at least 90 days after the final day represented in the aggregate. Ninety days is a conservative publication-delay assumption, not a measured guarantee of registration availability for every transaction. Histories freeze after 2020 for later validation/test dates. Missing history falls back through the fitted training imputer and an explicit missingness flag. No current or future sale enters its own aggregate. Geographic holdouts intentionally have no local training history.

Low-cardinality categorical variables use training-fitted one-hot levels, while high-cardinality location/text fields use training-only frequency encoding. Unknown categories become all-zero one-hot vectors or frequency zero. No target encoding is used. Lowercase/whitespace normalization and rented/rental wording normalization are applied. Property type helps distinguish missing flat-specific attributes from missing values in houses. Further model-specific categorical representations remain a benchmark choice.

Numeric predictors use training-fitted 0.1st/99.9th-percentile clipping, median centring, and standard-deviation scaling after clipping. Long-term year/time trends retain extrapolation. Target prices are not clipped. This limits the influence of implausible numeric extremes while retaining all sampled sales. Predictor clipping thresholds and medians are saved for exact reuse.

## Internal preprocessing experiments

A fixed Ridge diagnostic with penalty 100 compares 50,000 training observations through 2019 against 20,000 observations in 2020. IDs are ordered deterministically. All experimental imputation, clipping, scaling, and category maps are fitted on the earlier subset. Historical-price and district-centre features are omitted from this diagnostic to avoid using 2020-derived reference information. This diagnostic is a preprocessing comparison; Phase 5 provides the required model benchmark.

| Variant | MAE (£) | RMSE (£) |
|---|---:|---:|
| Median imputation, all diagnostic features | 86,322 | 206,960 |
| Property-type median imputation | 86,478 | 207,601 |
| Median imputation, cyclical terms removed | 86,403 | 206,933 |
| Median imputation, all time terms removed | 86,099 | 208,012 |
| Median imputation, missingness indicators removed | 86,619 | 207,002 |

The default pipeline uses median imputation with missingness indicators. Seasonal terms show only a small MAE change, and all-time-feature removal trades a slightly lower MAE for a higher RMSE. The benchmark retains time representations for controlled model comparisons. These results do not establish that time features fully explain nominal price inflation. The benchmark compares raw and log prices in nominal GBP without deflation.

Training-only clipping limits sensitivity to extreme covariates. Feature-wise DuckDB fitting and 5,000-row memory-mapped encoding bound preprocessing memory use.

## Artifacts and reproduction

- `data/phase4/features.parquet` contains engineered values, split labels, dates, and audit keys.
- `data/phase4/preprocessing.json` contains fitted transformations and the selected imputation method.
- `data/phase4/training_price_history.parquet` and `training_district_centres.parquet` preserve training-only references.
- Each split directory contains `X.npy`, `y.npy`, `transactionid.npy`, `property_group.npy`, and `sale_date.npy`. Load large arrays using `numpy.load(path, mmap_mode='r')`.
- `reports/phase4/feature_manifest.json` preserves feature order, and the CSV reports preserve sampling, availability, overlap, and experiments.

Run `.venv/bin/python scripts/phase4.py` to rebuild. Use `--preprocess-only` to reuse the engineered Parquet dataset and refit preprocessing. Call `transform` with the saved model's `fields` dictionary and `method` for consistent encoded values after deriving the input features. The [website README](../../website_files/README.md) describes how the app uses the saved project artifacts.

Verification confirms 953,044 unique transactions, finite encoded matrices, matching row/target/identifier lengths, 94 input features, 292 encoded columns, and zero historical-availability violations. The [Phase 5 benchmark](../phase5/findings.md) uses these frozen inputs.
