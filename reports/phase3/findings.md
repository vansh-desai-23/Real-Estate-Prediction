# Phase 3 findings and decisions

Analysis covers all 10,722,890 Phase 2 sales, from 2 October 2008 through 31 October 2024. Aggregates describe the retained linked population. They are affected by certificate availability and the filtering rules.

## Prices and time

Median nominal price is £225,000 and mean price is £290,830. The interquartile range is £148,000–£345,000. The 99th percentile is approximately £1.296 million. Values range from £1 to £68.25 million, including 847 prices flagged for review. Those extremes remain in the audit dataset.

Price skewness is 21.27, compared with 0.30 for log-price. The benchmark compares raw and log-price models and reports original-currency metrics. Low nonzero prices and extreme dimensions require a documented modeling sensitivity analysis. A positive value alone does not prove an arm's-length transaction or a correct measurement.

April 2020 has 23,057 retained sales, compared with 56,891 in March. June 2021 has 138,912 sales and a £335,000 median. These are descriptive shifts; changes in eligibility, property mix, and market conditions can all contribute. Monthly, quarterly, and year/property-type tables preserve the evidence for time-based validation.

The snapshot ends in October 2024, and recent sales may be affected by registration lag. The benchmark uses complete years through 2023; the partial 2024 snapshot is outside the primary evaluation.

## Seasonality

The analysis uses 15,381 district/property-type/year cells from 2011–2023, each with at least five transactions in every month. Each cell has equal weight. Subtracting each cell's annual mean log-price controls broad location/type mix and annual level. This yields monthly deviations from −2.58% to +2.12%.

Removing an additional pooled linear within-year trend reduces the range to −0.63% in November through +1.13% in June. This calculation is an exploratory decomposition. Within-cell changes in size, quality, tenure, and nonlinear trends remain potential confounders. Year-specific monthly estimates are saved for stability checks.

The preprocessing experiments compare calendar and cyclical time features while retaining a separate long-term trend. Descriptive monthly differences do not establish causal seasonal premiums.

## Relationships and multicollinearity

Pearson correlations across pairwise available observations are 0.945 between current energy efficiency and environmental-impact scores, 0.931 between habitable and heated room counts, and 0.898 between current emissions and heating costs. Log-price correlations are 0.483 with floor area and 0.451 with habitable rooms. Tables also cover area bands, age bands, ratings, tenure, and property types.

The benchmark compares regularized linear models and PCA on common splits, with training-only scaling and component extraction. These correlations are sensitive to outliers and describe the selected numeric panel, not every possible categorical dependency.

## Missingness and field quality

Full-population missingness reports cover all 80 candidate fields by year, county, NSPL region code, property type, and nominal-price band.

- Both secondary-heating efficiency fields are completely empty and already excluded from the candidate allowlist.
- Flat storey count is 96.4% missing overall. Among flats it is 78.2% missing; among houses it is almost entirely missing. Flat-specific absence is often inapplicability for houses, but still unknown for many flats.
- Floor energy-efficiency ratings are about 87.1% missing. Floor height is 56.4% missing and low-energy fixed-light count 58.9% missing.
- Habitable rooms are missing for 27.0% of flats, 20.6% of detached homes, 11.9% of semi-detached homes, and 10.0% of terraced homes.
- EPC tenure has capitalization and wording variants. It represents occupancy/rental status and differs from Land Registry freehold/leasehold tenure.
- The audit retains 2,179 unusual floor areas, 560 unusually large room counts, and 20,927 unusual floor heights. These flags identify review cases, not established errors.

Preprocessing normalizes category synonyms and compares median and property-type median imputation with missing indicators. Conservative dimension checks preserve unusual valid records. The candidate manifest contains 80 fields before engineering.

## Geographic coverage

The lookup has 2,709,658 unique postcodes. Its whole-UK coordinate screen flags 24,226 invalid or missing coordinate entries. Every retained sale nevertheless joins to a unique valid England/Wales coordinate in this snapshot. The join preserves all 10,722,890 rows without duplication.

Historical checks find 54,283 sales before the postcode's recorded introduction month, 1,777 sales using postcodes now terminated, and 168 sales after the recorded termination month. A terminated postcode can still be valid for an earlier sale. These dates are month-level metadata and require careful interpretation.

Snapshot maps use the postcode lookup; historical predictors mask coordinates with inconsistent postcode validity dates. Current administrative codes and deprivation fields are excluded from the current model feature allowlist. Coordinates are postcode representative locations, with limited property-level precision.

The 2021–2023 postcode-price map shows substantial geographic variation, including high-price concentrations in London and surrounding areas. The density map shows clustered transaction coverage. Postcode medians can be based on very few sales, and their nominal prices combine three years. The maps describe the retained population and do not quantify spatial autocorrelation or establish a neighbourhood effect.

## Outputs and verification

- `data/processed/clean_sales.parquet` is the Phase 2 audit/cleaning dataset.
- `data/processed/postcode_coordinates.parquet` is the normalized unique postcode lookup with validity dates and coordinate-validity flags.
- `reports/phase3/` contains reproducible aggregates and `validation.json`.
- `reports/phase3/figures/` contains seven PNG figures, all visually inspected for readable labels and layout.

Row counts reconcile across monthly, quarterly, geographic, and Phase 2 exclusion tables. Twelve months are present in the balanced seasonal analysis. Geographic matching partitions reconcile to the total population.

Reproduce with `.venv/bin/python scripts/phase3.py` followed by `.venv/bin/python scripts/plot_phase3.py`. The [Phase 4 decisions](../phase4/decisions.md) describe the modelling window, group sample, time and geographic splits, and training-only preprocessing.
