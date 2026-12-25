\# XGBoost Reproducibility Audit



\## Objective



Reproduce the original XGBoost validation scores and repeat

hyperparameter tuning using Adam's existing validation environment.



\## Environment



\- Operating system: Windows 11 (AMD64)

\- Python: 3.12.10

\- XGBoost: 3.4.1

\- Scikit-learn: 1.10.0

\- NumPy: 2.5.5

\- Pandas: 3.1.2

\- Joblib: 1.6.0



\## Methodology



\- Shared tuning runner: 90e1d62

\- Candidate registry: 41e01cc

\- Validation period: 2021-2023

\- Purged monthly walk-forward cross-validation

\- Unchanged parameter grids and preprocessing

\- No package installation or updates



\## Execution Results



| Item | Result |

| --- | --- |

| Completed candidates | 6/6 |

| Completed fits | 1926/1926 |

| Failed candidates | 0 |

| Parallel workers | 6 |

| Runtime | 114.58 seconds |

| Default BA matches | 6/6 |

| Default ROC-AUC matches | 6/6 |



\## Findings



All six default configurations exactly reproduced their

original validation BA and ROC-AUC scores.



Four candidates improved after tuning, while two retained

their default parameters.



The results support using the reproduced XGBoost experiment

for the combined tuning analysis, subject to team approval.



The individual cause of the original discrepancy was not

isolated because multiple environment components differed.



\## Output



results/summary/hyperparameter\_tuning/xgboost\_verified/



Osama's original results are preserved in commit b97ba69.



The reproduction results are stored separately.

Checkpoints remain local.



No 2024-2026 evaluation data was used for tuning.

