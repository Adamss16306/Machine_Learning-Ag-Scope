# Tuning candidates and combined CV analysis

## Published registry

The [shared candidate registry](../../results/summary/feature_experiments/tuning/selected_candidates.csv) was published in commit `41e01cc` on `sara-validation-analysis`. The source is the [validation shortlist](../../results/summary/feature_experiments/validation/analysis/tuning_candidates.csv) at `16913ea`. The registry preserves all 30 rows, their original order, the exact feature and window names, and the original decimal text of both scores. Only the requested columns are included.

```csv
candidate_id,feature_set,model,horizon_days,window_type,validation_ba,validation_auc
```

The registry contains two configurations for each of 15 model and horizon pairs. Each model has six candidates over 1, 7 and 30 days. Validation BA and AUC refer to the pooled 2021–2023 analysis. The review compares them with the independently reported default CV metrics.

IDs encode the model, calendar horizon, window and feature set. For example, `nb_30d_exp_forward` refers to Naive Bayes, 30 days, expanding history and `compact_plus_return133`. Scores, rank, file order and team assignment never enter an ID.

| Field | Code mapping |
|---|---|
| Model | dt = decision_tree, nb = naive_bayes, rf = random_forest, svm = svm, xgb = xgboost |
| Horizon | 01d, 07d, 30d |
| Window | roll = rolling, exp = expanding |
| Feature set | compact = compact, forward = compact_plus_return133, backward = backward_without_volume_relative_31 |

From the repository root, run `python -m src.tuning_analysis.registry` to verify the existing file. If absent, the command builds it from the frozen shortlist. An inconsistent existing file raises an error. The command never overwrites a registry.

## Scope and handoff

The [combined review](../../results/summary/hyperparameter_tuning/combined/README.md) covers all 30 candidates. The four approved folders use the [shared runner](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/commit/90e1d623dd350de84f61381ef4e5b2dff870a5df). Only Adam's verified XGBoost reproduction enters the comparison. Keep predictions and checkpoints local. Final export requires explicit team decisions.

### Shared runner input

Pass the published `selected_candidates.csv` explicitly with `--candidates` on every run. The runner's alternative validation shortlist generates different IDs. Keep the registry unchanged. The adapter accepts either LF or CRLF line endings. Each member folder needs the five original CSV files and `manifest.json`. No manual conversion is required.

The adapter validates completed runs, registry checksums, grids, feature lists, protocol, seed, cutoff, counts, candidate metadata, default and winning parameters, rank order, confusion totals and undefined metrics. It reads the runner's rolling configuration template separately from each candidate's actual window. It reconstructs expected monthly splits using the project's local H4 data, verifies boundaries, purging, counts, class totals and the December 2023 skip, then uses the reconstructed decision times, targets and labels for the internal row IDs. No models are fitted during analysis.

The six shared files contain aggregate evidence. They omit per-row scores and row hashes. The reconstructed IDs describe the expected calendar. Exact row provenance requires local source data and checkpoint signatures. Pooled ROC-AUC comes from the runner and cannot be recomputed from monthly summaries. Retain local checkpoints for reproducibility.

### Internal comparison format

The following normalized layout is retained for legacy inputs and synthetic tests. A comparison uses one format throughout.

### Summary input

One `summary.csv` per member, one row per candidate. The three files together must contain the full registry exactly once. The model, horizon, feature set and window must match the registry. The analysis accepts different member orderings and checks the union of their submissions.

```csv
candidate_id,feature_set,model,horizon_days,window_type,best_params,best_cv_ba,best_cv_auc,n_cv_folds,protocol_id,default_cv_ba,default_cv_auc
```

- `best_params` is a strict JSON object encoded as a CSV field. Duplicate keys, malformed JSON and non-finite numbers fail validation. Grid membership remains the shared runner's responsibility.
- `protocol_id` identifies the agreed purging, fold construction, scoring, preprocessing and aggregation rules. A versioned protocol identifier and row identities must come from the actual run records. Their equality cannot prove how a pipeline was fitted.
- Both default and tuned scores must be on the same CV protocol. Each numeric score is a fraction between 0 and 1. Leave undefined metrics blank. The module uses the reported aggregate scores because the protocol determines whether and how to pool or weight folds.
- `n_cv_folds` counts all evaluated splits, including splits with undefined metrics.

### Fold input

One `folds.csv` per member. Each candidate needs exactly one `default` and one `tuned` row per fold. The tuned rows describe the parameters in that candidate's summary.

```csv
candidate_id,variant,protocol_id,fold_id,train_rows_id,test_rows_id,max_train_target_time,test_start,test_end,max_test_target_time,balanced_accuracy,roc_auc
```

Use timezone-aware ISO timestamps. The latest training label must be known strictly before the test split starts. The exclusive test boundary cannot exceed 1 January 2024 UTC and all test targets must precede that date. Candidate identity, protocol, fold identities, training and test rows, timestamps and defined metric coverage must match between default and tuned variants. Different window types can use different training histories.

Within each model and horizon pair, both candidates must share the protocol, test folds, test row identities, target boundaries and defined fold coverage. Unequal coverage stops the comparison. All-undefined metrics cannot carry a numeric aggregate. Missing metrics are never replaced by zero or 0.5.

## Review workflow

From the repository root, verify the 25 pinned files and reproduce the 30 candidate comparisons, 90 yearly rows and 15 pending proposals in a new folder.

```powershell
python -m src.tuning_analysis.review --output local/review
```

The shared `combined_tuning.csv` retains every candidate, both sets of reported CV scores, paired gains in percentage points, defined and undefined fold counts, the defined fold IDs and the population standard deviation across defined scores in percentage points. The deviation is empty for fewer than two defined scores. Rank is assigned within each model and horizon by descending tuned BA and then descending tuned AUC. Exact ties share a dense rank. Missing BA or AUC leaves the rank blank. The review command also emits `yearly_performance.csv` and `recommendations.csv`. The proposal IDs use a distinct column so a proposal file cannot be passed directly as an approval.

### After the team approves 15 IDs

Use a separate review CSV with a `candidate_id` column containing one approved ID per model and horizon. Rank alone never triggers an export. The reviewer may select a lower-ranked configuration. The command below is for the post-review stage only.

```powershell
$root = "results/summary/hyperparameter_tuning"
python -m src.tuning_analysis "$root/sara" "$root/svm" "$root/adam" "$root/xgboost_verified" --reviewed-ids local/approved.csv --output local/reviewed
```

The module rechecks the inputs, rejects missing, duplicate, unknown or unscored choices and requires all 15 pairs. It writes `combined_tuning.csv` and `selected_configurations.csv` to a new directory. The latter preserves the approved order and has exactly the agreed nine columns.

```csv
candidate_id,feature_set,model,horizon_days,window_type,best_params,best_cv_ba,best_cv_auc,n_cv_folds
```

## Verification

```powershell
python -m pytest tests/test_tuning_analysis.py tests/test_tuning_runner_adapter.py tests/test_tuning_review.py -q
python -m pytest tests -q
```

Registry tests check exact score strings and stable IDs. Synthetic tests cover comparisons, ties and the explicit review step. Native adapter tests use Sara's completed results and deliberately corrupt temporary copies to check rejection of partial runs, incorrect grids, inconsistent folds, invalid ranks and changed scores. No holdout results inform these tests or the registry.
