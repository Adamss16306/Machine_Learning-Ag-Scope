# Combined Feature Set Experiments

## Objective

Evaluate selected feature combinations using the same methodology
as the individual feature screening experiments.

## Feature Sets

| Set | Features | Assigned To |
|---|---:|---|
| Compact | 6 | Sara |
| Extended | 9 | Adam |

Feature combinations are defined in `configs/feature_sets.yaml`.

The original experimental settings are loaded from
`configs/feature_experiments.yaml`.

## Methodology

- Screening period: 2016–2020.
- Rolling training window: 12 months.
- Testing window: 1 month.
- Prediction horizons: 1, 7, and 30 calendar days.
- Five machine learning algorithms.
- Purged walk-forward evaluation.
- Preprocessing fitted on training data only.
- Hyperparameter tuning disabled.
- Test observations aligned with the original baseline.
- Pooled Balanced Accuracy as the primary evaluation metric.

## Usage

Run the compact feature set:

```powershell
python -m src.feature_experiments.feature_set_runner --feature-set compact
```

Run the extended feature set:

```powershell
python -m src.feature_experiments.feature_set_runner --feature-set extended
```

## Expected Results Per Feature Set

- 900 model fits.
- 119,145 predictions.
- 15 pooled evaluations.
- 75 yearly evaluations.

Outputs are saved to:

`results/summary/feature_experiments/feature_sets/`

Raw prediction files are excluded from Git.

## Testing

```powershell
python -m pytest tests/test_feature_experiments.py tests/test_feature_sets.py -q
```

All 77 tests passed during runner preparation.

Full experiment execution and result comparison are pending.