# Ag-Scope — Silver Price Direction Classification

An-Najah National University · Computer Science Apprenticeship Program, AI Track · Machine Learning (Fall 2026)

Ag-Scope models **binary direction (Up vs. Down/unchanged)** of XAGUSD at 1, 7 and 30 calendar days, using the team's supplied four-hour OHLCV dataset. The Streamlit dashboard supports both this time-series workflow and generic binary classification on uploaded CSV files. This is an academic experiment, not a trading recommendation.

## Data quality, EDA and application

| Task | Status / evidence |
|---|---|
| Data quality | Completed and executed: cleaned CSV and four audit CSVs |
| EDA | Completed: notebook with executed outputs, 8 chart files and summary tables |
| Streamlit app | Implemented; tested with Streamlit AppTest and actual trained model bundles |
| Streamlit Community Cloud | Deployment-ready project configuration and instructions below; public publication still requires the team's GitHub/Streamlit access and dataset publication rights |

### Data quality results

Source: the supplied `data/raw/XAGUSD_H4.csv` (timestamp in Unix milliseconds; provider/license unverified). 37,797 raw observations, 18,733 excluded before 2015, 19,064 clean observations from 2015-01-01 20:00 UTC through 2026-12-02 20:00 UTC. No missing cells, invalid OHLC prices, negative volume, duplicates, or backward timestamps in the selected data. There are 630 irregular intervals (622 weekend-spanning and 8 other long gaps), and 113 flagged suspicious return jumps. Gaps are not filled and flagged valid prices are retained. No future values are used to clean the data.

See:
- `data/processed/xagusd_h4_clean.csv`
- `results/summary/quality_checks.csv`, `quality_missing.csv`, `quality_irregular_intervals.csv`, `quality_flagged_observations.csv`
- `notebooks/01_EDA.ipynb` (actual executed outputs and interpretations)
- `results/summary/eda_*.csv` and `eda_*.png`

## Run the combined project

Use Python 3.12 and a fresh environment. The ML package pins match the Part A export manifest. Older dashboard environments with scikit-learn 1.8 cannot reliably load the new models.

```powershell
py -3.12 -m venv .venv-ag
.\.venv-ag\Scripts\python.exe -m pip install -r requirements.txt
.\.venv-ag\Scripts\python.exe -m pytest -q
.\.venv-ag\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit. For an authorized Streamlit Cloud deployment use **app.py** as the main file and Python 3.12. Verify data redistribution rights before publication. No cloud deployment is included.

### Dashboard

Open the sidebar to change modes and switch between saved models and training. On small screens, use **Menu** at the upper left. In the prediction views, expand the table or performance section for details. In generic training, the selected positive target value becomes class 1 and the other value becomes class 0.

- **Time-series mode → Load saved** uses Adam's original fitted pipelines and 18 predictors at the H4 closing time. Choose the CV winner for each horizon or one of the five model families. SVM outputs are decision margins. Other model scores are probabilities of Up. Historical selections can include training dates.
- **Part A results** shows the team's original test metrics, baseline comparisons, confusion matrices, ROC plots and feature importance for the three CV winners. The results apply to the original experiment, independent of uploads.
- **Part B results** compares expanding and rolling windows for each model or baseline. The table averages valid test blocks with equal weight and lists the count for each metric. Single-class blocks have no ROC AUC or balanced accuracy. Those two averages use 130, 129 and 98 blocks at 1, 7 and 30 days respectively in the published run. The chart and CSV download use the original block scores.
- **Time-series mode → Train** is a separate interactive demonstration with one candidate and five chronological CV folds. It uses the same closing-time features and labels and does not overwrite the original exports. CSV uploads need timestamp (H4 open, Unix milliseconds), open, high, low, close and volume from 2015 onward. Uploads exclude bars still forming. The original study date range is unchanged.
- **Generic tabular mode** supports a binary Iris example, CSV training, stratified validation, a prediction form and download of trained bundles. Only use trusted joblib files.

### Online market data

Select **Time-series mode → Load saved → Dataset → Online XAG/USD · OANDA Practice → Update market data**. No account is needed for repository data or CSV uploads. The update button requests 500 four-hour XAG/USD bid candles aligned to midnight UTC. It ignores unfinished candles, requires at least 37 completed bars and reuses responses for up to 60 seconds. It never sends an order, edits the repository dataset, combines feeds or retrains the saved models.

For online updates only, configure an [OANDA practice account](https://developer.oanda.com/rest-live-v20/development-guide/) with access to XAG/USD and a matching [API token](https://developer.oanda.com/rest-live-v20/authentication/). Put the following two values in the app's private Streamlit secrets or a local `.streamlit/secrets.toml` at the repository root. The same names are supported as environment variables.

```toml
OANDA_PRACTICE_ACCOUNT_ID = "your-practice-account-id"
OANDA_PRACTICE_TOKEN = "your-practice-token"
```

Restart Streamlit after configuration. Keep these values private. Never commit the secrets file or share a token in chat. Check the provider's data permissions before enabling shared or public access. The app caches market bars across sessions. A failed update keeps the last successful snapshot in the current session with a warning, or shows no online prediction if none exists.

All three outputs are classifications relative to the selected close. A target is 1, 7 or 30 calendar days after that close, even for historical examples. Evaluation uses the first available close at or after the target. A delayed feed or a closed market can make the latest bar older than today. OANDA volume counts price updates, which can differ from the study feed. The original Part A evaluation does not measure performance on these new candles.

### Reproduce Sarah's audit and exploratory analysis

```powershell
.\.venv-ag\Scripts\python.exe app.py quality
.\.venv-ag\Scripts\python.exe app.py eda
.\.venv-ag\Scripts\python.exe -m notebook notebooks/01_EDA.ipynb
```

The dashboard package uses `configs/dashboard.yaml`. Its original standalone experiment helpers are retained separately. Their feature CSV, experiment runs and demo exports have separate paths so they cannot replace Adam's outputs. The old time-series demonstration files at the top level of `saved_models/` are retained for reference and are not loaded by the new dashboard. Use the module below for Osama's Part B experiment. The dashboard's original prototype remains a separate demo.

### Adam's Part A pipeline

The CLI in `main.py`, `src/`, configuration in `configs/config.yaml`, original tests, reports and exported Part A files are preserved from Adam's branch. Read the [features](docs/card_1/README_Labels_and_Features.md), [evaluation](docs/card_2/README_Results.md), [importance](docs/card_3/README.md) and [model usage](docs/card_4/README_Usage.md) notes.

The dashboard needs no retraining. To rerun the research pipeline deliberately in a separate working copy, use the following commands in order. Training can take a long time and the later stages require the resulting local checkpoints. Keep reports and exports from a given run together.

```powershell
.\.venv-ag\Scripts\python.exe main.py features
.\.venv-ag\Scripts\python.exe main.py part-a
.\.venv-ag\Scripts\python.exe main.py importance
.\.venv-ag\Scripts\python.exe main.py export-models
```

### Osama's Part B pipeline

The dashboard reads the published results from `results/summary/part_b/`. The walk-forward runner uses `configs/part_b.yaml` and `src/part_b/` for splitting, tuning and checkpoints. It shares Part A's features, pipelines and evaluation code. This isolates the inner holdout from Part A's cross-validation and checkpoint signatures.

For a deliberate rerun, use a separate working copy. The runner saves partial progress over the metrics CSV and produces an uncompressed predictions CSV. The original compressed predictions remain available in Git.

```powershell
.\.venv-ag\Scripts\python.exe main.py features
.\.venv-ag\Scripts\python.exe -m src.experiments_part_b
```
