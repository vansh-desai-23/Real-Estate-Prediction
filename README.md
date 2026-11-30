# Property Atlas

Property Atlas predicts residential sale prices in England and Wales and provides a Streamlit interface for property search, model comparison and nearby estimates on a map. The project compares 36 model variants with chronological validation and separate temporal and geographic holdouts.

The selected raw-price XGBoost model achieves validation MAE of £54,646, temporal-test MAE of £70,492 and unseen-district MAE of £102,257. See the [report](Real_Estate_Price_Prediction_Report.pdf) for methodology, evaluation and interpretation.

## What is included

- Website and ML pipeline source code, configuration and tests.
- Aggregate evaluation tables, analysis findings and report figures.
- The report PDF, [matching text source](reports/Submission_Report.md) and [PDF generator](scripts/build_submission_report.py).
- A manifest recording the original inference artifacts and their hashes.

**All website runtime assets are included**, using Git LFS for the property data, nine trained models and fitted preprocessing. A clone with Git LFS installed can run the website after installing Python dependencies. No training or separate data download is needed for the website.

Raw source bundles, intermediate processing files, training arrays and original experiment directories are excluded. These are needed only to reproduce training and some supplementary analyses. Existing local files remain intact. The main folder is canonical; older `exports/` copies are not part of the repository.

## Clone and run the website

Install Git LFS before cloning. On Ubuntu/Debian:

```bash
sudo apt-get install git-lfs
git lfs install
```

Clone the repository using its GitHub URL, then run these commands from the cloned project root:

```bash
git lfs pull
python3.12 -m venv .venv
.venv/bin/python -m pip install -r website_files/requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

Open http://localhost:8501. A normal Git LFS-enabled clone downloads assets automatically; `git lfs pull` also handles clones where downloading was skipped. Use Git clone with LFS rather than relying on GitHub's source ZIP, which may contain only pointer files. Model inference runs locally. Internet access is needed for installation, the initial asset download and map tiles.

Python 3.12 and the pinned runtime requirements match the saved models. The runtime files occupy approximately 403 MiB before Git transfer compression, including the full prepared feature file and all nine model bundles. Training source data is separate and is not required to run the website.

See the [website guide](website_files/README.md) for folder contents. The root launcher and standalone website use the same backend.

## Publishing the repository

Install Git LFS and run `git lfs install` **before staging files**. The included `.gitattributes` routes runtime assets through LFS. Keep it committed together with `.gitignore` and the runtime files. GitHub rejects the large property and random forest files if they are committed as ordinary Git blobs. LFS transfers are subject to the repository owner's GitHub storage and bandwidth allowance.

## Optional full-pipeline reproduction

The following steps rebuild the original processing, training and analyses. They are **not needed to run the included website**. Use Linux because training scripts use `fcntl` for locking. Install additional dependencies:

```bash
.venv/bin/python -m pip install -r requirements.txt -r requirements-phase5.txt -r requirements-report.txt
```

### Obtain and rebuild the source data

This is the full computational reproduction route. Data processing and model fitting take substantial disk space and several hours; the original benchmark takes roughly 12 hours on the original machine. Do not run this route merely to launch an existing website.

### 1. Obtain the source files

Request/download UK Data Service study **857911**, *House Price Per Square Metre in England and Wales, 1995–2024*, DOI **10.5255/UKDA-SN-857911**. Follow the provider's access and licensing terms. Use the same release and retain its licence documents. The pipeline expects these exact paths:

```text
857911_bundle_1/epc_2024.csv
857911_bundle_2/tranall_link_26122024.csv
857911_bundle_2/LRPPD_26122024.csv
857911_bundle_2/NSPL21_NOV_2024_UK.csv
```

The postcode file is the November 2024 National Statistics Postcode Lookup. A different release can change schemas, row counts and results. The scripts include checks against the original release's counts.

### 2. Audit, clean, explore and prepare features

```bash
.venv/bin/python scripts/audit_phase1.py
.venv/bin/python scripts/phase2.py
.venv/bin/python scripts/phase3.py
.venv/bin/python scripts/plot_phase3.py
.venv/bin/python scripts/phase4.py
```

These steps produce `data/processed/`, `data/phase4/` and phase reports. Phase 4 fits preprocessing on training rows and prepares the deterministic property-group sample and fixed chronological/geographic splits.

### 3. Train and freeze the benchmark

```bash
.venv/bin/python scripts/phase5.py check
.venv/bin/python scripts/phase5.py pilot
.venv/bin/python scripts/phase5.py tune
.venv/bin/python scripts/phase5.py train
.venv/bin/python scripts/phase5.py status
.venv/bin/python scripts/phase5.py freeze
.venv/bin/python scripts/phase5.py evaluate
```

Follow the [training guide](docs/guides/PHASE5_RUN.md). The runner prints its experiment path under `runs/phase5/`. Record that path: rebuilding files changes their metadata, so the new run identifier can differ from the original `1e9965a91cdf6c52`. Resuming with unchanged inputs reuses completed jobs.

### 4. Evaluate and calibrate

Replace `YOUR_RUN_ID` below with the identifier printed by Phase 5:

```bash
.venv/bin/python scripts/phase6.py all --run runs/phase5/YOUR_RUN_ID
.venv/bin/python scripts/phase6_followup.py --run runs/phase5/YOUR_RUN_ID
```

Phase 6 includes computationally expensive ablation fits. See the [analysis guide](docs/guides/PHASE6_RUN.md). Record the output path under `runs/phase6/`, which contains `uncertainty.json`.

Supplementary analyses require original pipeline outputs beyond the website runtime assets. See the [analysis input reference](docs/guides/ANALYSIS_INPUTS.md) for exact inputs and run-path arguments. The checked-in report and tables describe the original run, not a newly trained run.

### 5. Assemble the website artifacts

```bash
.venv/bin/python scripts/prepare_website_assets.py \
  --run runs/phase5/YOUR_RUN_ID \
  --analysis runs/phase6/YOUR_ANALYSIS_ID --check
.venv/bin/python scripts/prepare_website_assets.py \
  --run runs/phase5/YOUR_RUN_ID \
  --analysis runs/phase6/YOUR_ANALYSIS_ID
```

This copies the prepared feature data, preprocessing, configuration and nine original-feature model bundles, and refreshes artifact hashes. It expects the original website's model variant names and selected raw XGBoost model. If retraining selects different variants or a different winner, reconcile the model mapping and recommendation labels in `website_files/backend.py` and `website_files/app.py` first; do not silently label a different model as the original winner. A new run requires its own metrics and report updates.

Then launch Streamlit using the command above.

## Tests and report generation

```bash
.venv/bin/python -m unittest discover -s tests
.venv/bin/python scripts/build_submission_report.py
```

The full test suite includes pipeline integration checks requiring original training outputs as well as the included website assets. See the [analysis input reference](docs/guides/ANALYSIS_INPUTS.md) for the clone-supported checks. Tests do not run dataset-scale training. Report generation uses the included summary tables and figures and does not retrain models.

## Layout and results

| Path | Purpose |
| --- | --- |
| `website_files/` | Canonical UI, inference backend and runtime configuration |
| `app.py` | Root Streamlit launcher |
| `scripts/` | Processing, training, analysis and report generation |
| `tests/` | Pipeline and website regression checks |
| `ui/` | Original pipeline backend used by reference tests |
| `reports/` | Findings, aggregate tables and figures |
| `docs/guides/` | Training, evaluation and UI guides |
| `data/`, `runs/` | Ignored local pipeline outputs |

- [Benchmark findings](reports/phase5/findings.md)
- [Held-out evaluation](reports/phase6/findings.md)
- [Cross-model explanations](reports/phase6/cross_model_explanations.md)

The [report PDF](Real_Estate_Price_Prediction_Report.pdf) is the submission deliverable and links to this [GitHub repository](https://github.com/vansh-desai-23/Real-Estate-Prediction).
