# Validation analysis for Ag-Scope

## Run the paired analysis

From the repository root in the project Python environment, run the following command after unpacking both local prediction bundles and checking out their corresponding manifests and baseline files.

```powershell
python -m src.validation_analysis
```

The default input directory is `results/summary/feature_experiments/validation/`. The command writes all 13 CSV tables to a new `analysis/` directory underneath it. It leaves the input files unchanged. Missing files, invalid metadata, mismatched observations or an existing output directory stop the run. No training, tuning or automatic selection takes place.

For a separate local exchange folder, use `--root PATH` pointing to the parent of both windows. Optional arguments are `--candles PATH` for the independent H4 source, `--output PATH` for a new destination and `--top-k N` for candidate ranks per pair. Run `python -m src.validation_analysis --help` for details. A failed export leaves no partial set of reports.

### Expected local layout

```text
results/summary/feature_experiments/validation/
    rolling/
        baseline_predictions.csv
        baseline_metrics.csv
        baseline_summary.csv
        feature_sets/
            compact/
                predictions.csv
                manifest.json
            compact_plus_return133/
                predictions.csv
                manifest.json
            backward_without_volume_relative_31/
                predictions.csv
                manifest.json
    expanding/
        (same layout)
```

Keep prediction files and exchange archives local. Git ignores the raw prediction CSVs and ZIPs under this validation directory. Each file uses the runner's original headers. The adapter maps `model` to `baseline` in memory for all three baseline files only. All model predictions retain `model`. Raw scores from both windows are necessary to calculate pooled ROC AUC.

Prediction rows contain `decision_time`, `target_time`, `horizon_days`, `y_true`, `y_pred`, `score`, `score_type`, `model`, `window_type`, `block_id`, `test_start` and `test_end`. Model files also contain `feature_set`. Use UTC timestamps, integer calendar horizons, binary labels with UP as 1 and finite scores oriented toward UP. Test months use inclusive starts and exclusive ends. Scores within a pooled series must have the same type.

The adapter verifies monthly baseline metrics and pooled baseline summaries against raw predictions using the project evaluator. Counts, confusion cells and all six metrics must agree, including undefined single-class values. It also checks monthly boundaries and, when present, the training start and prediction UP rate. `always_up` is the matching baseline from screening.

## Independent calendar and skipped blocks

The CLI builds the split calendar directly from `data/raw/XAGUSD_H4.csv`, independently of all runner output. It converts candle opens in milliseconds to UTC and adds four hours. Only decisions in [2021-01-01, 2024-01-01) reach target construction. The project target function finds the first eligible close at or after 1, 7 or 30 calendar days. Unknown targets are omitted separately per horizon. The CLI always passes this calendar to the analysis. The low-level DataFrame interface's baseline fallback is unsuitable for accepting runner results.

Each model and baseline series must match every eligible decision, target timestamp and label for its horizon. Reordering rows is allowed. Duplicate decisions, cross-window metadata, out-of-period targets and common omissions across all submitted files invalidate the comparison. Counts are derived from the calendar.

The current H4 calendar has no eligible 30-day target for December 2023. Its first December decision is 1 December at 00:00 UTC and its last close is 30 December at 00:00 UTC. The earliest requested target would be 31 December. The analysis permits this one exception only when the independent calendar and **all six** manifests agree. If the calendar is complete, every skip list must be empty. Other missing months fail validation.

The schedule contains 36 months × 3 horizons × 5 models per feature set. With one confirmed empty horizon-month and no training for that block, this implies 535 fits per set and 1,605 per window. These are calendar projections. The adapter checks actual reported fits and row counts before computing any ranking.

## Manifest contract for the shared runner

The runner's final validation manifest has not yet been published. The adapter uses the existing feature-set manifest with the following proposed validation fields. Keep the mapping in `src/validation_analysis/adapter.py` synchronized with the runner when it lands.

| Location | Required meaning |
|---|---|
| `feature_set`, `features`, `feature_count` | Directory name, exact ordered screening features and their count |
| `completed_fits`, `prediction_count` | Actual fits and number of model rows in this feature set and window |
| `window_type` | `rolling` or `expanding`. A singleton `config.splitting.window_types` can also identify the run |
| `skipped_blocks` | List of unique horizon-month objects, empty when nothing was skipped. Each entry has `horizon_days` and `month` (YYYY-MM) or a UTC `test_start`. Optional `block_id` is one-based |
| `config.project`, `config.data` | Seed 42, H4 data and millisecond timestamps |
| `config.experiments.validation` | `start_date` of 2021-01-01 and exclusive `end_date` of 2024-01-01 |
| `config.splitting` | History starts 2015-01-01, monthly test and step, 12-month rolling length where applicable and `purge_overlapping_labels=true` |
| `config.training` | `hyperparameter_tuning=false` and `train_only_preprocessing=true`. The latter flag may also be recorded at the manifest root |
| `config.models`, `config.targets.horizons`, `config.baselines`, `config.evaluation.primary_metric` | Five agreed models, horizons 1/7/30, Always UP and balanced accuracy |

For the confirmed exception the proposed skip list is `[{"horizon_days": 30, "month": "2023-12"}]`. One entry covers all models for that feature set and window. The manifest records the training declarations. Only the runner's implementation and split tests can demonstrate train-only fitting and strict purging (`train_target_time < test_start`).

**Verification status.** Adapter tests use a synthetic runner tree. The independent calendar has also been checked against the project H4 timestamps. No real validation performance or model choice is reported here.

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
python -m pytest tests/test_validation_adapter.py tests/test_validation_analysis.py tests/test_validation_inputs.py -q
python -m pytest tests -q
```

Tests use synthetic predictions, including unequal sample sizes, missing rows, different file orderings, single-class periods and ties. No market data is required for the analysis tests. Document actual results and decisions only after reviewing both windows together.
