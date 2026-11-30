# Phase 7 Streamlit property estimator

## Launch

Run from the project root with a virtual environment at `.venv`.

```bash
.venv/bin/python -m pip install -r requirements-ui.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open [localhost:8501](http://localhost:8501). The root `app.py` delegates to `website_files/app.py`. The website package contains the data, configuration and nine saved models. Its backend has no imports from the training pipeline. See `website_files/README.md` for standalone setup and restart Streamlit after replacing artifacts.

## Estimate a property

1. Filter by location, property type, optional postcode or postcode prefix, floor-area range in square metres and habitable-room range. Search covers 2022 and 2023 temporal and geographic holdout sales. Flats are the default property type. Records without area or room counts are excluded by those filters.
2. Select an existing property from the results. All matches are available in pages of six. The estimate uses the selected record as stored, including its sale date and features.
3. Choose a model and select **Show estimate**. The recommended models are raw-price XGBoost, log-price LightGBM and log-price XGBoost, ranked by validation MAE. Only raw-price XGBoost has a calibrated range. Changing the search or model clears the displayed estimate until a new estimate is requested.
4. Open the optional model comparison or nearby-estimate table for more detail. The map shows the chosen model's predictions for up to 1,000 distinct nearby held-out flats at their recorded dates. It excludes other records for the selected property. The selected property is teal, postcode matches are red, and other nearby properties are blue.

These estimates are historical. The positions represent postcodes, and markers can overlap. The basemap needs internet access. The nearby-estimate table can be used offline. See the [evaluation findings](../../reports/phase6/findings.md) for observed coverage and limits.

## Checks and report figures

```bash
.venv/bin/python -m unittest discover -s tests -p 'test_ui.py'
.venv/bin/python scripts/plot_phase7.py
```

Six automated UI tests cover prediction parity, historical comparables, search constraints and bounds, full counts for large result sets, holdout-only search and estimate state. Browser layout and WebGL rendering require a visual check. The report figures are the [efficiency chart](../../reports/phase7/efficiency.png) and [feature analysis chart](../../reports/phase7/feature_analysis.png).
