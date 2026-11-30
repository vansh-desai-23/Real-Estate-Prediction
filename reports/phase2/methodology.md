# Phase 2 methods and decisions

The primary task is residential price estimation at the start of the recorded sale day. The dataset represents standard category A sales. The pipeline retains all eligible years, with modelling windows and train/test splits defined in Phase 4.

## Reproduction

Run `.venv/bin/python scripts/phase2.py` from the project root. Dependencies are pinned in `requirements.txt`. Source and intermediate Parquet checkpoints are keyed by query text, source size/mtime, and upstream checkpoint signatures. Temporary files are promoted to completed checkpoints after successful writes. The original local run writes `reports/phase2/run.log`; execution logs and intermediate checkpoints are not distributed. The included [saved summary](summary.json) records the cleaning results.

## Identity and duplicate checks

Count transaction identifiers and certificate identifiers across the complete sources. Conflicting sale or property identity versions are excluded. For duplicate transaction keys, inspect every original field to count exact duplicates. Certificate keys occurring more than once are excluded from certificate history selection. Retain legitimate repeat sales and report repeat groups using register identifiers and normalized address hashes.

Register building reference number is the primary certificate-history key. Where missing, use UPRN, then the original certificate key as a last fallback. Histories with multiple positive UPRNs are quarantined. This conservative rule can lose legitimate records following identifier changes. The source EPC file has no addresses, so independent validation of the publisher's original address match is unavailable. Identifier linkage reconstructs historical information using a later data snapshot and cannot establish that every original address match is correct.

## Certificate availability

Select the latest certificate lodgement date strictly before the sale date. Resolve same-date certificates by latest lodgement timestamp, then certificate key. Require a valid inspection date on or before lodgement and a certificate no older than ten calendar years. A newer invalid certificate leads to rejection instead of silently selecting a superseded certificate. Audit replacement counts and ages. Same-sale-day certificates are excluded because the transaction contains no reliable time of day.

The published method matches addresses and selects an EPC close to the transaction date, potentially after sale. `classt=11` denotes a single EPC match and `classt=12` multiple EPC matches. It is not a match-confidence measure. [Published methodology](https://ucl.scienceopen.com/document_file/cd1d29cd-2201-48c1-a5ec-26f35d24f158/ScienceOpen/ucloe-02-019-correct.pdf), [field definitions](https://data.london.gov.uk/download/epo9w/5313e02a-6f0c-4bca-8294-5be87a631160/Readme.pdf)

The ten-year limit is a modeling eligibility choice informed by EPC guidance. It does not certify that an assessment remained physically accurate after renovations. [Government EPC guidance](https://www.gov.uk/selling-a-home/energy-performance-certificates)

## Data cleaning and leakage audit

| Feature group | Decision |
|---|---|
| Sale price | Target only; retain positive finite values including expensive properties. |
| Price per area | Exclude entirely from the processed dataset because it incorporates the target. |
| Transaction/property/certificate IDs and addresses | Matching, audit, repeat-property grouping; identifiers excluded from predictor allowlist. |
| Sale date | Split key and later calendar-feature engineering. |
| Prior EPC physical, fabric, energy, and heating fields | Candidate predictors after time selection and field validation. Potential-performance values are certificate-time estimates of possible improvements. |
| EPC inspection/lodgement dates | Availability checks and audit roles. |
| EPC administrative fields and transaction purpose | Audit roles, excluded from candidate predictor allowlist. |
| Match class and record/category status | Audit and scope selection, excluded from predictor allowlist. |
| 2023 district code assigned using 2024 lookup | Excluded from initial predictor allowlist because the lookup postdates the historical sale. |
| Sale-record location and tenure | Candidate predictors; later geography joins and fitting remain train-only. |
| Historic price aggregates | Training-only historical inputs with explicit publication-lag assumptions. |

Normalize whitespace and explicit missing-value sentinels. Parse numeric values, null non-finite values, constrain percentages to 0–100, require nonnegative integral counts, positive habitable-room counts and positive floor dimensions. Modeled energy consumption and emissions may be negative for exporting properties and are not automatically truncated. Missing values remain explicit until training-fitted imputation.

Gross house/flat class conflicts are excluded. Geographic-label disagreements are retained as audit flags because historical changes and different administrative labels can explain discrepancies. EPC TENURE describes owner occupation or rental status, whereas Land Registry duration describes freehold/leasehold. They cannot be directly reconciled. The legacy tenure_disagreement flag is always false and is excluded from predictors; its zero count provides no evidence of agreement. Price flags below £1,000 or above £10 million, areas below 10 or above 1,000 m², room counts above 30, and unusual ceiling heights are review thresholds, not automatic exclusion rules. Thresholds are project choices. The pipeline reports these flags without fitting target-dependent cutoffs.

The current government field dictionary is newer than the 2024 data. Historical identifier names and legacy energy-efficiency score definitions are explicitly overridden in the generated dictionary. [Official dictionary](https://get-energy-performance-data.communities.gov.uk/guidance/data-dictionary)

## Verification

Require unique transaction IDs, at least 100,000 retained sales, positive finite targets, valid prior EPC chronology and age, no `priceper`, and at least 50 varying candidate fields. Reconcile exclusion counts and report them by year, district, type, and fixed nominal-price bands. Compare coverage against original category A residential PPD records.

The cleaned dataset feeds the [Phase 3 exploratory analysis](../phase3/findings.md). Imputation, feature selection and holdout definition are documented in the [Phase 4 preprocessing decisions](../phase4/decisions.md).
