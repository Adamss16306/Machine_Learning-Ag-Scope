# SVM tuning on the 2021–2023 development period

This separate submission covers all six SVM IDs in the [published candidate registry](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/blob/41e01cc1d234a4dd5cf0d4ec87ee530ee8b4b552/results/summary/feature_experiments/tuning/selected_candidates.csv). It extends Sara's previous Decision Tree and Naive Bayes submission. Include a single copy of these IDs in the combined analysis. If another team member has also run SVM, reconcile the two runs before combining folders.

## Results

Tuning improved pooled balanced accuracy and ROC-AUC for both one-day candidates and the 30-day expanding candidate. The other three retained the default parameters. The largest change was +2.977 percentage points for `svm_30d_exp_compact`. The runner prioritizes pooled BA, then pooled ROC-AUC and finally parameter order. Scores below are percentages. Changes are in percentage points. Coverage counts months with both metrics defined.

| Candidate | C | Gamma | Default BA | Best BA | BA change | Default AUC | Best AUC | Coverage |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `svm_01d_exp_compact` | 10.0 | scale | 52.053 | 52.729 | +0.676 | 52.310 | 52.638 | 36/36 |
| `svm_01d_roll_compact` | 10.0 | scale | 51.119 | 52.055 | +0.936 | 51.625 | 52.350 | 36/36 |
| `svm_07d_roll_compact` | 1.0 | scale | 53.751 | 53.751 | +0.000 | 55.722 | 55.722 | 35/36 |
| `svm_07d_roll_forward` | 1.0 | scale | 52.674 | 52.674 | +0.000 | 54.697 | 54.697 | 35/36 |
| `svm_30d_roll_compact` | 1.0 | scale | 51.797 | 51.797 | +0.000 | 54.404 | 54.404 | 26/35 |
| `svm_30d_exp_compact` | 1.0 | 0.01 | 51.712 | 54.689 | +2.977 | 51.468 | 53.429 | 26/35 |

Each row reports the best parameter option for that candidate. The validation shortlist and tuning share the same development period, so these results cannot estimate independent holdout performance. No 2024–2026 outcomes entered tuning or selection. Final configuration decisions remain pending team review.

## Method and audit

- The unmodified [shared runner](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/commit/90e1d623dd350de84f61381ef4e5b2dff870a5df) used an RBF SVC with decision function scores, seed 42, training-only preprocessing and strict label purging. Each candidate kept its registered 12-month rolling or expanding history. The manifest stores the rolling configuration template. Actual windows appear in the fold definitions.
- Each candidate evaluated the default and six grid entries. The explicit C=1, gamma=scale point repeats the default. Both were retained for protocol consistency. Empty JSON denotes the default. This produced 42 candidate and parameter evaluations across 1,498 fits.
- There were 214 eligible candidate-months. The 30-day horizon skipped December 2023 for both candidates. Each one-day candidate had 36 defined months, each seven-day candidate had 35 of 36, and each 30-day candidate had 26 of 35. Across all options, 140 single-class evaluations retained their observations in pooled scores with monthly BA and AUC left blank.
- The six defaults were checked against the frozen registry and local validation predictions, including all 214 monthly score records. The audit matched the model inputs and metrics to the local checkpoint signatures and records. The native analysis adapter verified all 18 assigned IDs across the two submissions, including the corresponding fold calendars, parameter order, confusion matrices and default references.

## Reproduction

Use the published registry with the pinned shared runner checkout. Choose a fresh output directory. On Windows, use short paths for the output and joblib temporary files.

```powershell
python -m src.feature_experiments.tuning_runner --candidates selected_candidates.csv --models svm --dry-run
python -m src.feature_experiments.tuning_runner --candidates selected_candidates.csv --models svm --n-jobs 4 --output-dir svm
```

Share the original five CSVs, completed manifest and this README. Keep checkpoints and predictions local. Pass both the earlier Sara folder and this SVM folder to the combined CLI alongside results for the 12 remaining Random Forest and XGBoost candidates. The full comparison requires 30 unique IDs.
