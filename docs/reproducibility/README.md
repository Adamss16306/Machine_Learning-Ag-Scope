# XGBoost Reproducibility Analysis

## 1. Objective

This report compares the original XGBoost hyperparameter tuning experiment conducted by Osama with the verified reproduction conducted by Adam.

The objective is to document the observed reproducibility discrepancy, compare the execution environments and experimental results, and establish a justified recommendation for the combined tuning analysis.

## 2. Experiment Provenance

| Item | Original Experiment | Verified Experiment |
|---|---|---|
| Owner | Osama | Adam |
| Branch | osama-feature-tuning | adam-xgboost-reproduction |
| Results commit | b97ba69 | e726af9 |
| Shared tuning runner | 90e1d62 | 90e1d62 |
| Candidate registry revision | 41e01cc | 41e01cc |
| Completed candidates | 6/6 | 6/6 |
| Completed fits | 1926/1926 | 1926/1926 |
| Failed candidates | 0 | 0 |
| Parallel workers | 12 | 6 |
| Runtime (seconds) | 106.80 | 114.58 |
| Random seed | 42 | 42 |

Original results:

`results/summary/hyperparameter_tuning/osama/`

Verified results:

`results/summary/hyperparameter_tuning/xgboost_verified/`

Both experiments are preserved separately.

## 3. Execution Environment Comparison

| Component | Osama | Adam |
|---|---|---|
| Operating system | macOS 26.6.2 | Windows 11 |
| Architecture | x86_64 | AMD64 |
| Python | 3.11.18 | 3.12.10 |
| XGBoost | 3.2.0 | 3.4.1 |
| Scikit-learn | 1.9.1 | 1.10.0 |
| NumPy | 2.4.6 | 2.5.5 |
| Pandas | 3.1.2 | 3.1.2 |
| Joblib | 1.6.0 | 1.6.0 |

Both environments use the x86-64 architecture family. However, their operating systems, Python versions, XGBoost versions, Scikit-learn versions, and NumPy versions differ.

Adam performed the reproduction using his existing validation environment without installing or updating packages.

The individual contribution of each environment difference was not isolated through controlled experiments. Therefore, the discrepancy cannot be attributed exclusively to the XGBoost version.

## 4. Dataset Integrity and Line Endings

Both experiments used the same XAGUSD H4 dataset:

`data/raw/XAGUSD_H4.csv`

### Raw SHA256

Osama:

`c1207d69a43fb897507ebc54bb9c7a42b81160dbda72d9e631164a8c41007195`

Adam:

`4e7fe37093b4513ee4f0d0525e0d0830addd5808eb70877b0ea13e28af8359e0`

### Normalized SHA256

After replacing CRLF line endings with LF, both datasets produced the following SHA256:

`c1207d69a43fb897507ebc54bb9c7a42b81160dbda72d9e631164a8c41007195`

| Dataset property | Osama | Adam |
|---|---:|---:|
| CRLF sequences | 0 | 37798 |
| LF characters | 37798 | 37798 |
| Data observations | 37797 | 37797 |
| Line ending convention | LF | CRLF |

The normalized hashes confirm that the inspected dataset contents are identical after line-ending normalization.

The raw dataset hash difference is explained by LF versus CRLF representation rather than a difference in the underlying market observations.

The candidate registry raw hashes and source signatures also differ between the two experiments. These differences are consistent with platform-specific line-ending conversion, but their normalized equivalence was not independently established in this audit.

## 5. Experimental Protocol

Both experiments used:

- The same shared tuning runner revision.
- The same six XGBoost candidate configurations.
- Monthly purged walk-forward validation.
- The 2021–2023 validation period.
- An exclusive validation cutoff of 2024-01-01 UTC.
- The same selected feature sets and feature ordering.
- The same rolling and expanding training-window strategies.
- Training-only preprocessing.
- Random seed 42.
- Balanced Accuracy as the primary selection metric.
- ROC-AUC as the secondary selection metric.

The parameter grid was unchanged:

| Parameter | Values |
|---|---|
| learning_rate | 0.03, 0.1 |
| max_depth | 2, 4 |
| n_estimators | 150, 300 |

Each candidate evaluated eight grid combinations and one default configuration.

The 1-day and 7-day candidates used 36 validation folds each, while the 30-day candidates used 35 eligible folds each.

Both experiments completed 1926 model fits.

No observations from the 2024–2026 further evaluation period were used for tuning or configuration selection.

## 6. Default Score Comparison

All metrics below are expressed on a scale from 0 to 1 and rounded to six decimal places for presentation.

### 6.1 Balanced Accuracy

| Candidate | Original Validation | Osama Default | Adam Default |
|---|---:|---:|---:|
| xgb_01d_roll_compact | 0.517150 | 0.519456 | 0.517150 |
| xgb_01d_exp_backward | 0.516607 | 0.511168 | 0.516607 |
| xgb_07d_roll_compact | 0.528330 | 0.534503 | 0.528330 |
| xgb_07d_exp_forward | 0.518822 | 0.523439 | 0.518822 |
| xgb_30d_exp_forward | 0.539540 | 0.541279 | 0.539540 |
| xgb_30d_exp_backward | 0.537582 | 0.536582 | 0.537582 |

### 6.2 ROC-AUC

| Candidate | Original Validation | Osama Default | Adam Default |
|---|---:|---:|---:|
| xgb_01d_roll_compact | 0.519899 | 0.522504 | 0.519899 |
| xgb_01d_exp_backward | 0.511089 | 0.512038 | 0.511089 |
| xgb_07d_roll_compact | 0.543587 | 0.550568 | 0.543587 |
| xgb_07d_exp_forward | 0.532282 | 0.533235 | 0.532282 |
| xgb_30d_exp_forward | 0.537551 | 0.536578 | 0.537551 |
| xgb_30d_exp_backward | 0.543225 | 0.541295 | 0.543225 |

### 6.3 Reproducibility Findings

Osama's default configurations produced discrepancies relative to the original validation scores.

Adam's reproduced default configurations achieved exact matches for all six candidates in both Balanced Accuracy and ROC-AUC.

These exact matches were established using the original full-precision scores, not the rounded values displayed in this report.

## 7. Tuned Score Comparison

| Candidate | Osama BA | Adam BA | Osama AUC | Adam AUC |
|---|---:|---:|---:|---:|
| xgb_01d_roll_compact | 0.524228 | 0.520484 | 0.530454 | 0.517323 |
| xgb_01d_exp_backward | 0.517532 | 0.518369 | 0.513203 | 0.514290 |
| xgb_07d_roll_compact | 0.535067 | 0.530122 | 0.546577 | 0.533586 |
| xgb_07d_exp_forward | 0.523439 | 0.530365 | 0.533235 | 0.542803 |
| xgb_30d_exp_forward | 0.542558 | 0.539540 | 0.539793 | 0.537551 |
| xgb_30d_exp_backward | 0.536582 | 0.537582 | 0.541295 | 0.543225 |

Both experiments improved Balanced Accuracy for four candidates relative to their respective default references. Two candidates retained their default configurations in each experiment.

The verified experiment achieved higher selected Balanced Accuracy for three candidates and lower selected Balanced Accuracy for the remaining three.

Consequently, the verified experiment is not uniformly superior in predictive performance.

## 8. Selected Hyperparameter Comparison

The parameter tuples below follow this order:

`(learning_rate, max_depth, n_estimators)`

| Candidate | Osama | Adam |
|---|---|---|
| xgb_01d_roll_compact | (0.1, 4, 150) | (0.1, 2, 300) |
| xgb_01d_exp_backward | (0.03, 2, 300) | (0.03, 2, 300) |
| xgb_07d_roll_compact | (0.1, 2, 150) | (0.1, 4, 150) |
| xgb_07d_exp_forward | Default | (0.03, 4, 150) |
| xgb_30d_exp_forward | (0.1, 4, 150) | Default |
| xgb_30d_exp_backward | Default | Default |

The selected hyperparameters differ for four of the six candidates.

Default indicates that the existing model configuration was retained without applying parameter overrides.

These differences demonstrate that execution-environment differences may affect both validation scores and the resulting hyperparameter selection.

## 9. Limitations

The reproduction establishes that the original validation scores can be reproduced in Adam's existing environment.

However:

- Multiple software and operating-system components differed simultaneously.
- No controlled single-component version experiment was performed.
- Historical package versions from the original validation execution were