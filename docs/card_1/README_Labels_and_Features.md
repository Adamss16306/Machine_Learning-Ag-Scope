# Card 1 — Labels and Features

Trello card: **Labels (1 day, 7 days, 30 days) and features**

## Objective

Prepare calendar-based direction labels and causal features
for silver price classification.

## Documentation

- [Label generation](README_Labels.md)
- [Feature engineering](README_Features.md)

## Files

| File | Responsibility |
| --- | --- |
| `src/target_engineering.py` | Labels and outcome timestamps |
| `src/feature_engineering.py` | Technical and calendar features |
| `tests/test_targets.py` | Label tests |
| `tests/test_features.py` | Feature and integration tests |
| `main.py` | Preparation commands and CSV export |
| `configs/config.yaml` | Input/output paths and target horizons |

## Preparation Pipeline

Load → Validate → Clean → Build features → Add labels → Save CSV

Run from the project root:

```powershell
.\.venv\Scripts\python.exe main.py features
```

Output:

```text
data/processed/xagusd_h4_features.csv
```

The output path is configured under `data.features_path`.
Re-running the command updates the generated CSV.

## Verified Local Results

| Check | Result |
| --- | --- |
| Input rows | 19,064 |
| Warm-up rows removed | 36 |
| Output rows | 19,028 |
| Features | 18 |
| Missing feature values | 0 |
| Numerical features finite | Yes |
| Repository tests | 12 passed |
| Horizon subtests | 3 passed |
| Final test warnings | 0 |

Run the tests:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_targets.py tests/test_features.py -q
```

## Handoff Notes

- Select model predictors using `FEATURES`, not every output column.
- Exclude unknown labels separately for each horizon.
- Parse saved timestamp columns as UTC datetimes.
- Load calendar features as strings or categorical values.
- Fit learned preprocessing within training folds.
- Apply label purging in the splitting stage.

## Status

Implementation, local tests, and dataset export are complete.
The changes are ready for team review; commit and push are pending.

Model training, split implementation, and deployment are outside this card.