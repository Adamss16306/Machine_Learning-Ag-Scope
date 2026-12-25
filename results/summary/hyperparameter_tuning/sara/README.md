# Sara's tuning results for Decision Tree and Naive Bayes

## Scope

The [shared runner at 90e1d62](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/commit/90e1d623dd350de84f61381ef4e5b2dff870a5df) completed all 12 assigned candidates. The [registry at 41e01cc](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/blob/41e01cc1d234a4dd5cf0d4ec87ee530ee8b4b552/results/summary/feature_experiments/tuning/selected_candidates.csv) supplied the IDs and original window and feature definitions. The source, model grids, scoring rules and validation shortlist remained unchanged.

These are development results. The same 2021–2023 period informed both the shortlist and tuning. The team still needs to review all 30 candidates. No final configuration was selected and no 2024–2026 results entered this run.

## Pooled performance

BA and AUC are percentages. BA gain is measured in percentage points against each candidate's own default pipeline. Coverage counts monthly folds where BA and AUC were defined. The best option can be the default.

| Candidate | Default BA | Best BA | BA gain | Default AUC | Best AUC | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| `dt_01d_exp_backward` | 51.865 | 51.865 | +0.000 | 51.865 | 51.865 | 36/36 |
| `dt_01d_exp_forward` | 51.552 | 51.590 | +0.039 | 51.552 | 50.643 | 36/36 |
| `dt_07d_exp_compact` | 51.573 | 52.853 | +1.280 | 51.573 | 54.009 | 35/36 |
| `dt_07d_roll_compact` | 50.525 | 51.804 | +1.279 | 50.525 | 53.826 | 35/36 |
| `dt_30d_roll_backward` | 53.208 | 56.566 | +3.357 | 53.208 | 55.105 | 26/35 |
| `dt_30d_roll_forward` | 52.636 | 56.566 | +3.929 | 52.636 | 55.105 | 26/35 |
| `nb_01d_roll_forward` | 50.775 | 50.775 | +0.000 | 51.072 | 51.072 | 36/36 |
| `nb_01d_roll_backward` | 50.711 | 50.711 | +0.000 | 50.845 | 50.845 | 36/36 |
| `nb_07d_exp_forward` | 51.220 | 51.220 | +0.000 | 51.622 | 51.622 | 35/36 |
| `nb_07d_exp_backward` | 51.217 | 51.217 | +0.000 | 51.872 | 51.872 | 35/36 |
| `nb_30d_exp_forward` | 57.784 | 57.784 | +0.000 | 58.383 | 58.383 | 26/35 |
| `nb_30d_exp_backward` | 57.651 | 57.651 | +0.000 | 58.413 | 58.413 | 26/35 |

- Five Decision Tree candidates improved BA. The largest increase was 3.929 points for the rolling 30-day forward set. The two 30-day trees tied on both pooled metrics with the same depth, leaf size and class weighting. Keep both for review.
- The one-day forward tree gained 0.039 BA points and lost 0.908 AUC points. BA was the primary criterion.
- For each Naive Bayes candidate, all four options tied on pooled BA and AUC. Parameter order retained the default in all six cases. An empty JSON object in the best-parameter file means the original pipeline was retained.
- The 30-day folds have lower diagnostic coverage. Nine of 35 months contain a single class. Interpret stability across the 26 defined months alongside pooled scores.

## Protocol and checks

Each candidate retained its original rolling 12-month or expanding history. Training starts no earlier than January 2015. Each monthly split purges training labels at or after the test start and fits preprocessing on the training split only. Validation targets strictly precede January 2024 UTC. The random seed is 42. The runner orders pooled BA first, pooled ROC-AUC second and parameter ID last.

| Model | Candidates | Options including default | Fits |
|---|---:|---:|---:|
| Decision Tree | 6 | 13 | 2,782 |
| Naive Bayes | 6 | 4 | 856 |
| Total | 12 | 102 candidate and option combinations | 3,638 |

The independent split check verified 428 eligible candidate-months and four empty December 2023 blocks at the 30-day horizon. Across all parameter options, 340 single-class folds have blank BA and AUC. Their observations remain in the pooled metrics. All 12 default BA and AUC values matched the earlier validation results within 1e-12. Local checks reproduced the checkpoint signatures from the source data and verified every saved parameter result and fold score against the checkpoints. Pooled AUC requires continuous scores and cannot be rebuilt by averaging monthly AUC.

The runner suite passed 255 tests and 60 subtests. The analysis branch passed 321 tests and 60 subtests. A short temporary path was used for Windows file length limits. The first parallel launch stopped before completing any candidates. The unchanged runner resumed with a shorter joblib temporary directory.

## Reproduction

Run from the shared runner checkout with a local copy of the published registry and a new output directory. On Windows, use short paths for the checkout, joblib temporary files and output.

```powershell
python -m src.feature_experiments.tuning_runner --candidates selected_candidates.csv --models naive_bayes decision_tree --dry-run
python -m src.feature_experiments.tuning_runner --candidates selected_candidates.csv --models naive_bayes decision_tree --n-jobs 4 --output-dir sara
```

Share the five original CSV files and the completed manifest with this README. The manifest records a rolling validation template for every run. Candidate rows and fold definitions record the actual windows. The template's disabled tuning flag prevents nested tuning during evaluation. The outer search is recorded in the parameter files. Keep raw predictions and checkpoints local.
