# Validation analysis for Ag-Scope

**Status — analysis code and synthetic tests only.** No validation scores, trained models or final selections are included. The runner interface is provisional. This branch adds an analysis package without changing the shared runner, model settings or feature definitions.

## What the analysis compares

We compare the original Compact (`compact`), forward winner (`compact_plus_return133`) and backward winner (`backward_without_volume_relative_31`). The default plan expects rolling and expanding results for Naive Bayes, Decision Tree, Random Forest, SVM and XGBoost at 1, 7 and 30 calendar days. The three sets are fixed before validation. Screening scores never enter the ranking.

The analysis accepts decisions from January 2021 through December 2023 UTC. Every target must be at least the requested number of calendar days after its decision and strictly before 1 January 2024. This allows the first available close after a weekend. The split calendar should supply the exact target timestamp. Each test block is one calendar month, identified by decision time.

## Proposed handoff to the runner team

Agree on paths and column names before connecting the runner. These are internal fields, independent of filenames. Use one row per prediction, with a separate table for baseline signals shared across feature sets. Supply raw scores locally because pooled ROC AUC cannot be reconstructed from monthly AUC or confusion counts.

| Internal fields | Model predictions | Baselines | Independent split calendar |
|---|---|---|---|
| `decision_time`, `target_time`, `horizon_days`, `y_true` | Required | Required | Required |
| `window_type` | rolling or expanding | rolling or expanding | Omit |
| `feature_set`, `model` | Required | Omit | Omit |
| `baseline` | Omit | Signal name | Omit |
| `y_pred`, `score` | Binary label and finite UP score | Binary label and finite signal score | Omit |
| `test_start`, `test_end` | Optional pair | Optional pair | Optional pair |
| `block_id` | Optional | Optional | Optional |
| `score_type` | Optional | Optional | Omit |

Use UTC timestamps (naive values are interpreted as UTC), integer horizons and labels 0/1 with UP as 1. The score can be a probability or a signed decision function where larger values favor UP. If supplied, score type must stay constant within each pooled series. Optional monthly bounds use inclusive start and exclusive end. Block numbers may start at 0 or 1, consistently per table.

The default baseline is `always_up`, following screening. For multiple signals, use the agreed names, for example `Plan(baselines=("always_up", "train_majority"))`. Each signal needs a separate series per window and horizon. If identical baselines are repeated for each feature set in the runner output, verify equality in the adapter before retaining one copy.

### Example with caller-provided paths

```python
import pandas as pd
from src.validation_analysis import Plan, analyze, read_csv


def build_reports(model_files, baseline_files, calendar_file, output_dir):
    # Each file descriptor is (path, source_to_internal_column_map, constant_metadata).
    def combine(files):
        return pd.concat(
            [read_csv(path, columns=mapping, constants=meta)
             for path, mapping, meta in files],
            ignore_index=True,
        )

    tables = analyze(
        combine(model_files),
        combine(baseline_files),
        expected_rows=read_csv(calendar_file),
        plan=Plan(),
        top_k=2,
    )
    output_dir.mkdir(parents=True, exist_ok=False)
    for name, table in tables.items():
        table.to_csv(output_dir / f"{name}.csv", index=False)
    return tables
```

For example, a source column named `margin` can be mapped with `{"margin": "score"}`. A per-run file may supply `{"window_type": "expanding"}` as constant metadata. Conflicting values raise an error. Existing DataFrames can go directly to `analyze`. Keep raw prediction files outside tracked paths. The returned tables contain only aggregates.

### Integrity checks before comparison

- The expected grid comes from the plan, independently of the submitted runs. Both windows and every planned signal, feature set, model and horizon must be present. Duplicate decision times in a series are rejected.
- Every series must match the same reference rows for its horizon, including decisions, target times and true labels. Ordering in files can differ. Sample sizes are derived from these rows.
- Prefer an independent `expected_rows` calendar from the splitter, with one record per eligible decision and horizon. If omitted, the first rolling baseline provides the reference. This fallback detects unequal rows and missing months but cannot detect an observation omitted everywhere within an otherwise populated month.
- All 36 months are required by default for each horizon. If the split calendar confirms that no December 2023 decision at a horizon has an eligible target, agree on the empty block explicitly, for example `Plan(empty_blocks=((30, "2023-12"),))`. This is an exception for a verified empty final month only. The coverage report then shows zero rows for that block. Never extend the target cutoff, fabricate observations or count an empty evaluation as a successful fit.
- The planned grid has 36 × 5 × 3 = 540 fits per set and window, or 1,620 per window across sets. The runner must report actual fits and skipped blocks separately. Prediction counts cannot establish how a model was trained.

Before running, verify the runner manifest and split tests cover fixed feature order, seed 42, no tuning, 12-month rolling versus expanding history, train-only preprocessing and strict purging (`train_target_time < test_start`). These properties cannot be certified from test predictions alone.

### Calendar check for the current H4 file

At revision `b168e0a`, the first December 2023 decision was 1 December at 00:00 UTC. The last eligible close was 30 December at 00:00 UTC. Even the earliest December decision requires a close on or after 31 December for the 30-day horizon. The current splitter raises an error on an empty test window.

| Horizon | Scheduled months | Months with eligible targets |
|---|---:|---:|
| 1 day | 36 | 36 |
| 7 days | 36 | 36 |
| 30 days | 36 | 35 |

**Proposed handling, pending team agreement.** Keep all 36 months on both schedules and mark the final 30-day block as `skipped_no_eligible_targets`. If the runner skips training for this block, there are 535 evaluable fits per feature set and 1,605 per window. These are calendar projections, not completed training counts. Confirm the skip in both manifests before passing `Plan(empty_blocks=((30, "2023-12"),))`. The default plan still requires all months.

The following check uses only H4 timestamps. It follows the project's convention of adding four hours to candle opens and finding the first close at or after the requested horizon. It does not read prices or compute labels.

```python
import pandas as pd

opens = pd.read_csv("data/raw/XAGUSD_H4.csv", usecols=["timestamp"])
close = pd.to_datetime(opens.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=4)
times = pd.DatetimeIndex(close[close.between("2021-01-01", "2024-01-01", inclusive="left")])
assert times.is_monotonic_increasing and times.is_unique
for days in (1, 7, 30):
    eligible = times.searchsorted(times + pd.Timedelta(days=days)) < len(times)
    months = times[eligible].strftime("%Y-%m").unique()
    print(days, len(months), sorted(set(times.strftime("%Y-%m")) - set(months)))
```

## Metric and ranking decisions

The code calls the screening function `src.evaluation.evaluate_predictions` on concatenated predictions for each feature set, window, model and horizon. Annual scores are recomputed from the same rows grouped by decision year. Monthly scores are never averaged to approximate pooled scores.

- Report balanced accuracy (BA), ROC AUC, accuracy, precision, recall and F1. Single-class truth leaves BA and ROC AUC undefined. Zero-division handling for precision, recall and F1 follows the shared evaluator. A single-class month can still contribute observations to a valid pooled result.
- Means give every underlying configuration equal weight. A metric is undefined in a mean if any contributing cell lacks that metric. Coverage counts expose missing BA and AUC. BA and ROC AUC must both be defined for a rank.
- Dense ranks use descending BA, then descending ROC AUC at full precision. Exact ties share a rank. Candidate lists retain the first `top_k` ranks per model and horizon, ties included. Two ranks are shown by default for discussion. No training, tuning or automatic winner selection occurs.
- Rates and ordinary deltas are fractions. Fields ending in `_pp` are percentage points. Window differences are expanding minus rolling. Baseline differences are model minus matched baseline. Positive `up_bias_pp` means the model predicts UP more often than UP occurs.
- Stability uses the unweighted mean, range endpoints and population standard deviation of the three annual BA values. If any annual BA is undefined, these statistics stay empty and `defined_years` reports coverage. Pooled BA still determines the primary ranking.

## Output tables

| Table | Contents |
|---|---|
| `monthly_coverage` | Distinct eligible decisions and UP counts per horizon and month, with empty and single-class flags |
| `overall` | Feature set and window ranked across model and horizon pairs |
| `model_horizon`, `by_model`, `by_horizon` | Pair and marginal rankings across all remaining dimensions |
| `configurations` | Pooled metrics, global rank, within-pair rank, TN, FP, FN, TP and UP bias |
| `window_comparison` | Both windows and signed differences for each feature set, model and horizon |
| `yearly`, `yearly_overall`, `stability` | Annual configuration results, annual feature set and window means, and variation across years |
| `vs_baselines`, `yearly_vs_baselines` | Pooled and annual comparisons matched on window, horizon and, where applicable, year |
| `tuning_candidates` | Provisional shortlist per model and horizon with stability and baseline comparisons, one row per candidate and signal |

## Verification

Run from the repository root using the project Python environment.

```powershell
python -m pytest tests/test_validation_analysis.py tests/test_validation_inputs.py -q
python -m pytest tests -q
```

Tests use synthetic predictions, including unequal sample sizes, missing rows, different file orderings, single-class periods and ties. No market data is required for the analysis tests. Document actual results and decisions only after reviewing both windows together.
