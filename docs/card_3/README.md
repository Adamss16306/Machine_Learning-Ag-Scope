# Card 3: Feature Importance

Trello card: **Feature importance**

## Objective

Explain which features contribute to each Part A winner.

## Completed Checklist

- Select each horizon winner using training CV results.
- Compute built-in or time-ordered permutation importance.
- Export importance CSV files and PNG plots.

## Selected Models

| Horizon | CV Winner | Importance Method |
| --- | --- | --- |
| 1 day | SVM | Blocked permutation within training CV |
| 7 days | Decision Tree | Built-in impurity importance |
| 30 days | Decision Tree | Built-in impurity importance |

Selection uses CV F1, followed by CV accuracy and configured model order
to resolve ties. Final-test results are not used for selection.

## Implementation

| File | Responsibility |
| --- | --- |
| `src/visualization.py` | Winner selection, importance calculations, plots and export |
| `main.py` | Dispatch the importance command |
| `configs/config.yaml` | Permutation settings and output directory |
| `tests/test_importance.py` | Six tests for importance calculations and safeguards |

## Run

From the project root:

```powershell
.\.venv\Scripts\python.exe main.py importance
```

The command reads the latest Part A run and its saved checkpoints.
It verifies that the reconstructed training inputs match the checkpoints.

The final test is not evaluated, and Part A checkpoints are not modified.

## Output

Results from the completed run are stored in:

```text
results/summary/feature_importance/842c6a9f24f50293b106/
```

The directory contains:

- A combined `feature_importance.csv` with 54 rows.
- One importance CSV and PNG per horizon.
- Encoded-column importance details for the trees.
- Per-fold and per-repeat permutation details for SVM.
- SVM validation baseline scores.
- The selected-model table and a manifest.

Re-running the command replaces the importance reports for this run.

## Validation

The complete repository test suite passed locally:

```text
57 passed, 26 subtests passed
```

Importance generation completed successfully for all three horizons.

See [methods and results](README_Results.md) for calculation details
and interpretation.