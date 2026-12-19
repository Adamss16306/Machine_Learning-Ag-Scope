# Card 2 — Part A

Chronological 70/30 evaluation with purged expanding cross-validation.

## Documentation

- [Training and validation protocol](README_Protocol.md)
- [Results and interpretation](README_Results.md)

## Completed Work

- Chronological 70/30 splitting for each horizon.
- Five purged expanding validation folds within training data.
- Hyperparameter tuning for five algorithms and three horizons.
- Training-only preprocessing inside each pipeline.
- Checkpoint saving and reuse for each model/horizon.
- CV-based model selection before final-test prediction.
- Final-test evaluation against three baselines.
- Export of metrics, predictions, confusion matrices, and ROC plots.

## Recorded Run

```text
842c6a9f24f50293b106
```

A Run ID identifies an experiment using its dataset, fitted checkpoints,
and evaluation code. Keep generated folder names unchanged so references
and repeated runs remain consistent.

## Commands

Run from the project root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
.\.venv\Scripts\python.exe main.py part-a
```

The 51-test suite passed during code preparation.
The complete project-data experiment subsequently finished on Adam's machine.

## Output Location

```text
results/summary/part_a/
```

| Location | Contents |
| --- | --- |
| `checkpoints/` | Fitted pipelines, selected parameters, and CV results |
| `evaluations/` | Cached final-test predictions |
| `<run_id>/cv_summary.csv` | Best CV result for each model/horizon |
| `<run_id>/cv_results.csv` | All candidate search results |
| `<run_id>/selected_by_cv.csv` | One CV-selected model per horizon |
| `<run_id>/splits.csv` | Training/test boundaries and purged counts |
| `<run_id>/cv_folds.csv` | Validation boundaries and fold sizes |
| `<run_id>/comparison.csv` | Combined CV and final-test metrics |
| `<run_id>/test_metrics.csv` | Final metrics for models and baselines |
| `<run_id>/test_predictions.csv` | Labels, scores, outcomes, and timestamps |
| `<run_id>/confusion_matrices.csv` | TN, FP, FN, and TP counts |
| `<run_id>/plots/` | Three ROC figures and three confusion-matrix grids |
| `<run_id>/manifest.json` | Configuration, versions, selections, and run metadata |
| `latest.txt` | ID of the latest completed experiment |

## Resume Behavior

With unchanged training inputs, settings, dependencies, and relevant code,
completed model checkpoints are reused.

A completed final-prediction cache is also reused. Reports can then be
generated from saved predictions without predicting on the test set again.

If execution stops during a model, that unfinished model is rerun.
Previously completed matching checkpoints remain available.

## Status

Implementation, verification, and the full local experiment are complete.
Team review and Git commit/push are pending.