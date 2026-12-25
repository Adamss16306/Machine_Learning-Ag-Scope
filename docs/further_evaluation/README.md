# Further Evaluation

## Objective

Evaluate the final selected model configurations on the
2024–2026 evaluation period using fixed hyperparameters
and chronological walk-forward testing.

The runner does not perform hyperparameter tuning.

## Implementation

| File | Responsibility |
|---|---|
| `src/feature_experiments/evaluation_runner.py` | Configuration loading, training, evaluation and export |
| `src/feature_experiments/schedule.py` | Eligible evaluation blocks and split calendars |
| `src/evaluation.py` | Evaluation metrics and baseline predictions |
| `src/visualization.py` | Confusion matrices and ROC curves |
| `tests/test_further_evaluation.py` | Unit and synthetic integration tests |

## Input

The runner expects an approved `selected_configurations.csv`
file containing one configuration per model and horizon.

Required fields:

```csv
candidate_id,feature_set,model,horizon_days,window_type,best_params,best_cv_ba,best_cv_auc,n_cv_folds
```

The file must contain 15 unique model-horizon configurations.

Hyperparameters are stored as JSON and applied using
`pipeline.set_params()`.

## Experimental Protocol

| Setting | Value |
|---|---|
| Dataset | XAGUSD H4 |
| Evaluation start | 2024-01-01 |
| Evaluation end (exclusive) | 2026-12-01 |
| Prediction horizons | 1, 7, 30 calendar days |
| Window type | Selected Rolling or Expanding |
| Rolling training length | 12 months |
| First expanding training year | 2015 |
| Evaluation block | One month |
| Random state | 42 |
| Hyperparameter tuning | Disabled |

A fresh pipeline is fitted for every evaluation block using
the selected feature set and fixed hyperparameters.

## Leakage Prevention

- Strict chronological walk-forward splitting.
- Training targets must be known before the evaluation boundary.
- Preprocessing is fitted on training data only.
- Evaluation targets must remain inside the evaluation period.
- Model predictions must match the independent evaluation calendar.
- Empty blocks are only skipped when explicitly allowed by the schedule.
- Evaluation outcomes are not used to change configurations
  or hyperparameters.

Previously inspected evaluation years cannot be considered
completely untouched holdout data.

## Baselines

Each configuration is compared with:

- Always UP.
- Training majority.
- Previous-period direction.

Repeated identical baseline observations are deduplicated
before aggregation.

Comparisons preserve the selected window type and horizon.

## Usage

First validate the approved configuration file:

```powershell
python -m src.feature_experiments.evaluation_runner --check-input selected_configurations.csv
```

Run further evaluation only after the team approves
all final configurations:

```powershell
python -m src.feature_experiments.evaluation_runner --run selected_configurations.csv
```

The default output directory is:

```text
results/summary/feature_experiments/further_evaluation/selected_run/
```

Existing output directories are not overwritten.

## Outputs

- `selected_configurations.csv`
- `monthly_metrics.csv`
- `pooled_summary.csv`
- `yearly_metrics.csv`
- `predictions.csv`
- `baseline_predictions.csv`
- `baseline_summary.csv`
- `baseline_monthly_metrics.csv`
- `baseline_comparison.csv`
- `split_calendar.csv`
- `manifest.json`
- Confusion matrices and ROC curves in `plots/`

Raw prediction files are excluded from Git.

The manifest records the input selection file hash, evaluation
settings, completed fits and skipped blocks.

## Testing

```powershell
python -m pytest tests/test_further_evaluation.py -q
```

The 18 further evaluation tests passed locally.

Tests cover configuration validation, parameter loading,
chronological evaluation, target purging, empty blocks,
baseline deduplication, pooled metrics and synthetic
result exports.

## Status

The further evaluation runner is implemented and tested
using synthetic observations.

Actual evaluation is pending the approved configurations
and hyperparameters from the team.

Model packaging and dashboard updates remain separate tasks.