# Ag-Scope combined tuning review

**Decision requested:** review 15 proposals, including nine pairs flagged below. All choices remain pending. Approving the XGBoost input resolved which run to use. The team still needs to approve the individual configurations.

The review covers 2021–2023. Thirty unique candidates formed 15 model and horizon pairs. All 8,988 fits completed, with 252 candidate and parameter combinations and zero failed candidates. All 30 defaults reproduced the original validation metrics across 1,070 candidate-months within 1e-12. Sixteen candidates improved pooled balanced accuracy (BA) and fourteen retained default settings.

## Proposed configurations

The [recommendations](recommendations.csv) include exact parameter JSON, alternatives, margins and flags. The [comparison](combined_tuning.csv) keeps all 30 rows. Scores in this table are percentages. Gain is the change in pooled BA over that candidate's default in percentage points (pp). SD is the population standard deviation of defined monthly BA in pp. The three year columns are pooled annual BA.

| Model | Days | Proposed ID | BA | AUC | Gain | SD | 2021 / 2022 / 2023 | Review notes |
|---|---:|---|---:|---:|---:|---:|---|---|
| Decision Tree | 1 | `dt_01d_exp_backward` | 51.865 | 51.865 | 0.000 | 5.40 | 53.112 / 51.455 / 50.979 | Routine |
| Decision Tree | 7 | `dt_07d_exp_compact` | 52.853 | 54.009 | +1.280 | 9.58 | 50.945 / 53.419 / 54.288 | Routine |
| Decision Tree | 30 | `dt_30d_roll_backward` | 56.566 | 55.105 | +3.357 | 15.98 | 51.564 / 55.324 / 63.338 | exact tie |
| Naive Bayes | 1 | `nb_01d_roll_forward` | 50.775 | 51.072 | 0.000 | 4.82 | 51.535 / 48.417 / 52.940 | BA margin under 0.10 pp, alternative leads in two or more years |
| Naive Bayes | 7 | `nb_07d_exp_forward` | 51.220 | 51.622 | 0.000 | 13.25 | 53.119 / 49.052 / 51.637 | BA margin under 0.10 pp, alternative has higher AUC |
| Naive Bayes | 30 | `nb_30d_exp_forward` | 57.784 | 58.383 | 0.000 | 14.24 | 54.176 / 59.579 / 59.067 | alternative has higher AUC |
| Random Forest | 1 | `rf_01d_roll_compact` | 52.068 | 52.588 | 0.000 | 6.34 | 53.554 / 52.367 / 50.464 | Routine |
| Random Forest | 7 | `rf_07d_exp_compact` | 53.685 | 54.871 | +1.209 | 13.61 | 54.088 / 51.367 / 55.806 | alternative leads in two or more years |
| Random Forest | 30 | `rf_30d_exp_forward` | 52.246 | 53.421 | 0.000 | 14.60 | 57.648 / 43.121 / 58.545 | alternative has higher AUC |
| SVM | 1 | `svm_01d_exp_compact` | 52.729 | 52.638 | +0.676 | 4.91 | 54.141 / 51.591 / 52.518 | Routine |
| SVM | 7 | `svm_07d_roll_compact` | 53.751 | 55.722 | 0.000 | 11.87 | 50.401 / 54.440 / 56.986 | Routine |
| SVM | 30 | `svm_30d_exp_compact` | 54.689 | 53.429 | +2.977 | 13.72 | 53.861 / 54.418 / 57.152 | alternative has higher AUC, alternative leads in two or more years |
| XGBoost | 1 | `xgb_01d_roll_compact` | 52.048 | 51.732 | +0.333 | 6.30 | 53.165 / 53.304 / 49.838 | Routine |
| XGBoost | 7 | `xgb_07d_exp_forward` | 53.037 | 54.280 | +1.154 | 14.81 | 54.901 / 53.613 / 50.796 | BA margin under 0.10 pp |
| XGBoost | 30 | `xgb_30d_exp_forward` | 53.954 | 53.755 | 0.000 | 10.55 | 53.267 / 51.465 / 61.675 | alternative has higher AUC |

## Reading the recommendations

Pooled BA determines the rank. Pooled ROC-AUC breaks BA ties. An exact tie keeps both candidates at rank 1. The comparison retains runner scores at full precision. Stability and yearly results provide supporting evidence. They do not reorder the candidates.

Review flags highlight an exact tie, a BA margin below 0.10 pp, an alternative with higher pooled AUC or an alternative that leads on BA in at least two years. The 0.10 pp cutoff is a review aid chosen for this report. It has no statistical significance interpretation. All 15 choices need approval, including the six routine pairs.

- **Decision Tree, 30 days.** Both rolling variants tie at 56.566% BA and 55.105% AUC. They have identical yearly BA, monthly BA and AUC dispersion, and winning parameters. The provisional recommendation is Backward for its six features versus Forward's seven. This simplicity preference requires team agreement.
- **Naive Bayes.** The 1-day Forward lead is 0.0633 pp and comes from 2023. At 7 days the Forward BA lead is just 0.0038 pp and Backward has higher AUC. At 30 days Forward leads BA and Backward leads AUC. All six retained defaults.
- **Random Forest.** At 7 days Expanding leads by 0.2732 pp overall, driven by 2023. Rolling leads in 2021 and 2022. At 30 days Forward leads on BA and Backward on AUC. Expanding Forward retains its default.
- **SVM, 30 days.** Expanding leads by 2.892 pp overall and has lower monthly BA dispersion (13.72 vs 19.40 pp). Its 2021 advantage of 11.20 pp outweighs losses of 3.73 and 1.89 pp in 2022 and 2023. Rolling has higher pooled AUC.
- **XGBoost.** At 7 days Expanding Forward leads Rolling Compact by only 0.0243 pp BA and 0.922 pp AUC. Rolling is more stable on monthly BA and leads in 2023. At 30 days Forward leads BA, Backward leads AUC, and both retained defaults.

## Approved inputs

| Folder | Branch | Revision | Candidates | Fits |
|---|---|---|---:|---:|
| sara | sara-validation-analysis | 7eda981 | 12 | 3,638 |
| svm | sara-validation-analysis | 7eda981 | 6 | 1,498 |
| adam | adam-rf-tuning | 62f3bb1 | 6 | 1,926 |
| xgboost_verified | adam-xgboost-reproduction | e726af9 | 6 | 1,926 |

The [source inventory](../approved_inputs.csv) pins the shared registry at `41e01cc` and six files per experiment using SHA256 after LF normalization. All four manifests identify shared runner `90e1d62`. Every input was compared to its source Git blob. The alternate XGBoost experiment remains archived at `b97ba69` and contributes no rows, scores, fits or parameters. The reproduction matched all six original XGBoost BA and AUC values exactly. It did not establish a unique cause of the earlier discrepancy.

## Evidence and limitations

- The review verifies the grids, default records, winner consistency, parameter ranks, feature order, registry metadata, fold coverage, seed 42 and chronological split definitions. Expanding history starts in 2015. Rolling history uses 12 months. Reconstructed training targets precede each test start and all eligible targets precede 1 January 2024 UTC. December 2023 has no eligible 30-day targets.
- [Default audit](default_audit.csv) and [monthly audit](monthly_audit.csv) record a separate cross-check against locally retained validation predictions. Original predictions were rescored using the project evaluator by candidate and month. Counts, class totals, confusion cells, accuracy, precision, recall, F1, BA and ROC-AUC were compared with parameter zero. Undefined metrics had to agree. No prediction rows or checkpoints are included. Aggregate agreement does not establish row-by-row equality of the tuning predictions.
- [Yearly performance](yearly_performance.csv) contains 90 candidate-year comparisons, grouped by the test month. Annual BA pools the four confusion counts before computing the two recalls. Monthly single-class observations remain included. Annual AUC diagnostics are unweighted means of defined monthly AUC values. The submitted files lack individual scores needed for pooled annual AUC. The primary comparison uses each runner's reported pooled 2021–2023 ROC-AUC.
- Defined monthly BA and AUC coverage is 36/36, 35/36 and 26/35 at 1, 7 and 30 days. There are 840 undefined values for each metric across all option-months. Those entries are never imputed. Paired gains compare a candidate with its own default. CSV scores use fractions and fields ending in `_pp` use percentage points.
- The development period informed both shortlisting and tuning. No 2024–2026 outcomes were used, no grid was modified and no further evaluation was initiated.

## Reproduce and approve

From the repository root, run `python -m src.tuning_analysis.review --output local/review` to verify the pinned inputs and regenerate the comparison, annual evidence and proposals. The two audit tables additionally require the original local validation predictions.

The nine fields in the existing export contract match Adam's runner at `497a5ff`. All 30 parameter objects passed pipeline parameter checks without fitting. The recommendations use `proposed_id` to keep the review separate from approval. After the team signs off on one ID per pair, follow the [reviewed export procedure](../../../../docs/tuning_analysis/README.md). No final configuration file is part of this review.
