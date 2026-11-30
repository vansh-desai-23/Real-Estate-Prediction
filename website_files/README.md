# Standalone Property Atlas website

This folder contains the standalone website, runtime configuration, property data, fitted preprocessing and all nine selectable models. Runtime binary assets are tracked with Git LFS. Install Git LFS before cloning and run `git lfs pull` from the repository if assets are missing. No training pipeline is required to run this website. See the [root setup instructions](../README.md#clone-and-run-the-website).

## Run from the existing project

From the project root:

```bash
.venv/bin/python -m streamlit run website_files/app.py --server.address 127.0.0.1 --server.port 8501
```

For the bundled theme, launch from inside this folder:

```bash
cd website_files
../.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

The root project's `app.py` is also a compatibility launcher pointing here.

## Run after copying this folder with its runtime assets elsewhere

Use Python 3.12, then run inside the copied `website_files` folder:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://localhost:8501. The Python environment is not bundled; install dependencies as above on a new machine. Internet is needed for installation and map basemap tiles. Local inference does not require an ML training server or API key.

## Contents

```text
app.py                         Canonical Streamlit UI
backend.py                     Standalone preprocessing, search and inference
requirements.txt               Exact installed runtime dependency versions
.streamlit/config.toml         Theme/settings
config/
  preprocessing.json           Training-fitted preprocessing
  feature_manifest.json        Ordered model inputs
  frozen.json                  Selected-model identity and hash
  uncertainty.json             Saved range calibration
models/                        Nine model.joblib bundles, renamed by variant
data/features.parquet         Property records and engineered inputs
artifact_manifest.json         Source provenance, sizes and SHA-256 hashes
```

`artifact_manifest.json` contains historical source paths for traceability only; the website never opens those paths. All runtime data/model paths resolve relative to `backend.py`. The copied artifacts occupy approximately 403 MiB. The data file is an unchanged copy of the prepared dataset; actual transaction prices are not displayed or used as model inputs.

The frozen model identity retains its original training job name, but verification resolves the corresponding model in this folder. No training scripts or PCA fitting code are needed. Only the saved inference operations are included.

## Verification performed

- Copied artifacts verified against source SHA-256 hashes.
- Exact input encoding and prediction parity for all nine models on a sampled property.
- Website copied to a temporary directory and exercised with access to the original project blocked (except the installed Python environment).
- Property search, estimate/map payload and model switching passed in isolation.
- Six existing backend/UI tests passed through the root compatibility launcher.

These checks validate data and UI execution, not browser WebGL rendering.

The compact submission copy contains 126,909 historical holdout rows, of which 99,973 meet the broadest search measurement limits (10–1,000 m² and 1–30 habitable rooms). Search excludes missing or out-of-bound measurements. Nearby model estimates use up to 1,000 distinct held-out flats at their recorded 2022–2023 sale dates and representative postcode locations.
