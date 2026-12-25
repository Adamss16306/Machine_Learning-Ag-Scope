# Expanding window validation, 2021–2023

The three screening finalists were evaluated on the same 14,215 eligible XAGUSD H4 observations per model. This report covers the expanding window only. Candidate selection for tuning is deferred until both windows have been compared on matching rows.

## Pooled results

For each model and horizon, the runner pools test predictions across months before scoring. Each of the 15 model–horizon pairs then contributes equally to the mean. BA is balanced accuracy. Gains are percentage points relative to the matching [Always UP baseline](baseline_summary.csv). UP is the positive class.

| Feature set | Inputs | BA | BA gain (pp) | ROC AUC | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| [Original Compact](feature_sets/compact/pooled_summary.csv) | 6 | 51.518% | +1.518 | 0.5184 | 51.557% | 0.5161 | 0.5520 | 0.5291 |
| [Forward selection](feature_sets/compact_plus_return133/pooled_summary.csv) | 7 | 51.685% | +1.685 | 0.5222 | 51.724% | 0.5179 | 0.5556 | 0.5321 |
| [Backward elimination](feature_sets/backward_without_volume_relative_31/pooled_summary.csv) | 6 | 51.505% | +1.505 | 0.5218 | 51.543% | 0.5161 | 0.5585 | 0.5320 |

## Balanced accuracy by decision year

Each cell averages the 15 pair scores recomputed from the decisions in that year. The pooled scores above use all eligible predictions across years.

| Feature set | 2021 | 2022 | 2023 |
|---|---:|---:|---:|
| [Original Compact](feature_sets/compact/yearly_metrics.csv) | 52.180% | 50.260% | 53.033% |
| [Forward selection](feature_sets/compact_plus_return133/yearly_metrics.csv) | 52.555% | 49.757% | 53.523% |
| [Backward elimination](feature_sets/backward_without_volume_relative_31/yearly_metrics.csv) | 52.778% | 49.300% | 53.126% |

## Coverage and integrity

| Calendar horizon | Evaluated months | Decisions per model |
|---|---:|---:|
| 1 day | 36 | 4,786 |
| 7 days | 36 | 4,767 |
| 30 days | 35 | 4,662 |
| **Total** | **107** | **14,215** |

The first December 2023 decision needed a 30-day outcome on or after 31 December. The last eligible H4 close was 30 December at 00:00 UTC. The runner recorded block 36 at 30 days as `skipped_no_eligible_targets`. No 2024 outcomes entered validation.

Each set completed 535 of 540 scheduled fits and produced 71,075 predictions, 535 monthly evaluations, 15 pooled evaluations and 45 annual evaluations. The three runs completed 1,605 fits and produced 213,225 model predictions in total. The [baseline manifest](baseline_manifest.json) reports baseline evaluations separately. The [split calendar](split_calendar.csv) contains decision and target timestamps, labels and horizons only.

The audit matched the calendar to independently reconstructed H4 rows and verified all 107 training boundaries. For each model, decisions, targets and labels matched the baseline. Confusion counts and metrics were checked against raw predictions, including ROC AUC from tied score ranks. Single-class groups retain undefined BA and ROC AUC.

Ten of the 107 eligible horizon-month blocks contained just one observed class. One was at seven days and nine were at 30 days. For example, all 124 seven-day outcomes in February 2022 were UP. These blocks contribute predictions to the pooled and annual metrics. They are distinct from the one empty block in December 2023.

## Reproduction

The shared runner at `0644ab8` was merged at `9947d69`. Training expanded from 1 January 2015. Only outcomes known strictly before the test month were eligible for training. Each pipeline fitted preprocessing on its training rows. All runs used Python 3.12.10, seed 42 and no hyperparameter tuning. The merged suite passed 269 tests and 60 subtests.

Use a separate checkout with the project dependencies and no existing expanding output directory. The commands below reproduce the runs from the repository root.

```powershell
python -m pytest tests -q
if ($LASTEXITCODE) { throw "Tests failed" }
python -m src.feature_experiments.validation_runner --window-type expanding --baseline
if ($LASTEXITCODE) { throw "Baseline failed" }
foreach ($name in "compact", "compact_plus_return133", "backward_without_volume_relative_31") {
    python -m src.feature_experiments.validation_runner --window-type expanding --feature-set $name
    if ($LASTEXITCODE) { throw "Run failed for $name" }
}
```

Raw predictions stay local. The [paired analysis instructions](../../../../../docs/validation_analysis/README.md) describe the inputs needed from both windows. The aggregate CSVs alone cannot reconstruct pooled ROC AUC across arbitrary subsets.
