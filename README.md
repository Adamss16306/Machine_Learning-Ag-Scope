# Ag-Scope — Silver Price Direction Classification

An-Najah National University · Computer Science Apprenticeship Program, AI Track · Machine Learning (Fall 2026)

Ag-Scope models **binary direction (Up vs. Down/unchanged)** of XAGUSD at 1, 7 and 30 calendar days, using the team's supplied four-hour OHLCV dataset. The Streamlit dashboard supports both this time-series workflow and generic binary classification on uploaded CSV files. This is an academic experiment, not a trading recommendation.

## Sarah's deliverables

| Task | Status / evidence |
|---|---|
| Data quality | Completed and executed: cleaned CSV and four audit CSVs |
| EDA | Completed: notebook with executed outputs, 8 chart files and summary tables |
| Streamlit app | Implemented; tested with Streamlit AppTest and actual trained model bundles |
| Streamlit Community Cloud | Deployment-ready project configuration and instructions below; public publication still requires the team's GitHub/Streamlit access and dataset publication rights |

### Actual data quality results

Source: the supplied `data/raw/XAGUSD_H4.csv` (timestamp in Unix milliseconds; provider/license unverified). 37,797 raw observations, 18,733 excluded before 2015, 19,064 clean observations from 2015-01-01 20:00 UTC through 2026-12-02 20:00 UTC. No missing cells, invalid OHLC prices, negative volume, duplicates, or backward timestamps in the selected data. There are 630 irregular intervals (622 weekend-spanning and 8 other long gaps), and 113 flagged suspicious return jumps. Gaps are not filled and flagged valid prices are retained. No future values are used to clean the data.

See:
- `data/processed/xagusd_h4_clean.csv`
- `results/summary/quality_checks.csv`, `quality_missing.csv`, `quality_irregular_intervals.csv`, `quality_flagged_observations.csv`
- `notebooks/01_EDA.ipynb` (actual executed outputs and interpretations)
- `results/summary/eda_*.csv` and `eda_*.png`

### Run on Windows (PowerShell / VS Code)

Extract this ZIP. Open the **Machine_Learning-Ag-Scope** folder (the folder containing `main.py`) in VS Code. Use **Python 3.12** for compatibility with the distributed joblib models.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run main.py
```

Open the Local URL printed in the terminal (normally `http://localhost:8501`). The virtual environment from the uploaded ZIP was not included: rebuild it for your machine.

### Demo workflow

- Time-series mode → Load saved → DecisionTree → Repository XAGUSD dataset. See the 1-, 7-, and 30-day predictions, original chronological test metrics, five CV folds, ROC, confusion matrices and feature importance. All five model families have saved bundles for all three horizons (15 time-series files). Choose another model or select **Train** to fit a model using the app's one-candidate grid.
- Choose Upload CSV to use your own OHLCV bars with the same headers and Unix millisecond timestamps; only the configured date window is retained. Training needs enough labeled bars and both classes in its folds.
- Generic tabular mode → Load saved: the included Iris example classifies versicolor vs virginica. Or choose Train, upload a CSV with a binary target, select the positive class and predictors, train with stratified 70/30 split and five stratified CV folds, and enter values in the prediction form. Download the fitted bundle if desired. Only load trusted joblib files.

**Model provenance:** bundles marked "app-smoke-fast-grid" were trained on the supplied data with the causal features and calendar labels, chronological 70/30 holdout and leakage-purged five-fold CV, with a single hyperparameter candidate. They are reproducible functional app demonstrations, **not final tuned Part A exports**. Metrics apply to the original evaluation split rather than a newly uploaded dataset. SVM demonstration feature importance uses a fixed 256-row sample of the held-out test partition to reduce execution time; other model importance uses the corresponding full test subset or built-in tree importance. Do not report these bundles as Adam's final tuned results.

### Reproduce Sarah's results

```powershell
.\.venv\Scripts\python.exe main.py quality
.\.venv\Scripts\python.exe main.py eda
.\.venv\Scripts\python.exe main.py features
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m notebook notebooks/01_EDA.ipynb
```

The existing folder structure is preserved. Relative paths and time settings live in `configs/config.yaml`; paths resolve from the repository root. Use the same paths on Linux/macOS with `.venv/bin/python`.

### Team integration — not final experiment results

The shared model/feature/split/evaluation/training interfaces and original MD's Part A/Part B orchestration are implemented for app integration. They can be run by the respective team members after review. The full grids, complete 130-window expanding/rolling Part B experiments, yearly selection and feature importance exports **were not executed in this delivery**.

```powershell
.\.venv\Scripts\python.exe main.py part-a
.\.venv\Scripts\python.exe main.py part-b
.\.venv\Scripts\python.exe main.py importance
.\.venv\Scripts\python.exe main.py export-models
```

For regenerating app demonstration models only, use `python main.py demo-models` after generating features. This may take several minutes and refuses to overwrite an official exported bundle.

The full Part A and B settings in `configs/config.yaml` default to `fast_mode: false`. Full Part A performs 70/30 chronological evaluation and five time-ordered, purged CV folds. Part B evaluates monthly 2016–2026 expanding and rolling windows with the specified final October–November test interval; truncated future labels naturally reduce late coverage. The CLI writes actual artifacts with fingerprints/checkpoints under `results/summary/`; do not confuse those with the standalone demo model manifest. Exporting completed Part A overwrites matching demo bundles with final trained bundles.

## Deployment on Streamlit Community Cloud

1. Confirm dataset redistribution rights, team repo/branch, and that the team agrees on publishing these contents. No remote repository was modified by this delivery.
2. Commit project files to the agreed GitHub repository, including `main.py`, `requirements.txt`, `configs/`, `src/`, the approved raw CSV, EDA outputs and the selected saved model bundles. Never commit `.venv/`, caches or secrets. `.gitignore` allows the supplied joblib bundles and their manifest.
3. In Streamlit Community Cloud, sign in using an account authorized for the repository, create an app, choose the repo and branch, and set **Main file path = main.py**. Select Python 3.12 in advanced settings. No secrets are needed. Deploy.
4. Verify the app opens without errors. Run the time-series saved-model prediction for each horizon, try the dataset upload, generic example and generic CSV training/prediction. Check the charts, test metrics and downloads. Use loading saved models for the usual hosted demo; SVM full training can be slow.
5. Share the resulting URL with the team; update this README with that real URL.

Published URL: **pending authorized deployment**. No URL has been invented.

