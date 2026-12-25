# Generic Hyperparameter Tuning

## Objective

Provide a shared, reproducible hyperparameter tuning runner for all five classification algorithms and the 30 shortlisted validation configurations.

## Development Protocol

- Development validation period: January 2021–December 2023.
- Historical training data starts in 2015.
- Monthly purged chronological walk-forward cross-validation.
- Preserve each candidate's rolling or expanding window.
- Rolling training window: 12 months.
- Training target timestamps must strictly precede the validation boundary.
- All development target timestamps must precede January 1, 2024.
- Preprocessing is fitted independently within each training fold.
- Random seed: 42.

The development period is used for both configuration selection and hyperparameter tuning. Its results must not be interpreted as independent final evaluation results.

## Hyperparameter Selection

The runner reuses the existing model pipelines and parameter grids.

Parameter combinations are ranked by:

1. Pooled Balanced Accuracy.
2. Pooled ROC-AUC.
3. Deterministic parameter order.

Default parameters are included as an eligible reference configuration.

Single-class validation folds retain their predictions, but their individual Balanced Accuracy and ROC-AUC are undefined.

## Input

The runner supports the agreed candidate CSV schema and the original validation-analysis candidate file.

## Usage

Inspect the complete tuning plan without fitting models:

```bash
python -m src.feature_experiments.tuning_runner --dry-run
```

Random Forest and XGBoost:

```bash
python -m src.feature_experiments.tuning_runner \
  --models random_forest xgboost \
  --n-jobs 4 \
  --output-dir results/summary/hyperparameter_tuning/osama
```

Add `--resume` to resume an interrupted run using the same configuration and output directory.

## Outputs

- `best_parameters.csv`: selected parameters for each candidate.
- `tuning_results.csv`: detailed parameter search results.
- `default_reference.csv`: untuned reference results.
- `fold_definitions.csv`: chronological split definitions.
- `fold_scores.csv`: individual fold metrics.
- `manifest.json`: reproducibility metadata and execution status.
- `checkpoints/`: completed parameter evaluations.

The selected parameters are stored as valid JSON compatible with `pipeline.set_params()`.

## Testing

```bash
python -m pytest tests/test_tuning_runner.py -v
```

The tests cover candidate loading, model filtering, parameter compatibility, chronological purging, train-only preprocessing, metric ranking, undefined metrics, checkpointing, and output generation.

## Scope

This stage selects fixed hyperparameters independently for each shortlisted configuration. It does not select final winning configurations or evaluate the 2024–2026 period.

Full tuning runs require team approval of the shared protocol.