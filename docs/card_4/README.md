# Card 4: Saving Models with Joblib

Trello card: **Saving models with joblib**

## Objective

Package all 15 tuned Part A pipelines with their preprocessing,
evaluation metadata, and available feature importance.

## Completed Checklist

- Export pipelines, evaluation metadata, and feature importance.
- Check exported sizes and verify loading and prediction without retraining.

## Implementation

| File | Responsibility |
| --- | --- |
| `src/model_export.py` | Export, load, predict, and verify saved bundles |
| `tests/test_model_export.py` | Six tests covering persistence and validation |
| `main.py` | Dispatch the export command |
| `configs/config.yaml` | Configure the export directory |

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe main.py export-models
```

The command reads existing Part A checkpoints and saved reports.
It does not retrain models or reevaluate the final test.

## Exported Models

Each of the following algorithms is exported for 1-, 7-, and 30-day
horizons:

- Naive Bayes
- Decision Tree
- Random Forest
- XGBoost
- SVM

Total: **15 models**.

## Output

Completed run:

```text
saved_models/part_a/842c6a9f24f50293b106/
```

The directory contains:

- Fifteen `.joblib` bundles.
- A JSON metadata file beside each bundle.
- `model_manifest.csv` with sizes, SHA-256 hashes, and verification results.
- A run manifest.
- Copies of evaluation reports and Card 3 importance reports.

Each bundle contains the fitted preprocessing and classifier pipeline,
the ordered feature list, metadata, and available feature importance.

Feature importance is included for the three CV winners from Card 3.
Other bundles explicitly store `None` and mark importance as not computed.

## Verification

Before export, training signatures and checkpoint identities are checked
against the saved Part A run.

For each model, predictions and scores are compared before and after
serialization using up to 32 evenly spaced retained training rows.

Labels must match exactly. Scores must match within numerical tolerance.
These checks verify serialization on the sample, not model accuracy.

The completed dataset run reported:

| Check | Result |
| --- | --- |
| Exported models | 15 |
| Verified models | 15 |
| Total joblib size | 22.678 MiB |
| Repository tests | 63 passed |
| Subtests | 31 passed |

The size total covers the joblib files, excluding copied reports and JSON.

See [loading and prediction](README_Usage.md) for usage.