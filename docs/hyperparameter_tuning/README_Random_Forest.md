\# Random Forest Hyperparameter Tuning



\## Objective



Improve the selected Random Forest configurations before further evaluation.



\## Methodology



\- Shared tuning runner: commit `90e1d62`.

\- Shared candidate registry: commit `41e01cc`.

\- Validation period: 2021-2023.

\- Purged monthly walk-forward cross-validation.

\- Rolling and expanding training windows.

\- Training-only preprocessing.

\- Primary selection metric: Balanced Accuracy.

\- Secondary selection metric: ROC-AUC.

\- Random state: 42.



\## Execution



| Item | Value |

| --- | --- |

| Candidates | 6 |

| Parameter options per candidate | 9 |

| Parameter evaluations | 54 |

| Completed fits | 1,926 |

| Failed candidates | 0 |

| Parallel workers | 6 |

| Runtime | 21.44 minutes |



\## Results



| Horizon | Window | Feature set | Default BA | Best BA | Gain (pp) |

| --- | --- | --- | --- | --- | --- |

| 1 day | Rolling | Compact | 52.07% | 52.07% | 0.00 |

| 1 day | Expanding | Compact | 51.69% | 51.91% | +0.23 |

| 7 days | Expanding | Compact | 52.48% | 53.68% | +1.21 |

| 7 days | Rolling | Compact | 51.90% | 53.41% | +1.51 |

| 30 days | Expanding | Forward | 52.25% | 52.25% | 0.00 |

| 30 days | Expanding | Backward | 51.68% | 52.07% | +0.39 |



\## Findings



\- Four candidates improved after tuning.

\- Two candidates retained their default parameters.

\- The largest BA improvement was 1.51 percentage points.

\- The highest BA was 53.68% for the 7-day expanding compact configuration.

\- The average BA improvement was 0.56 percentage points.



\## Validation



All six default BA and ROC-AUC scores exactly matched the

original validation results.



All result file validation checks passed.



The tuning process did not use the 2024-2026 evaluation period.



\## Output



Results are available in:



`results/summary/hyperparameter\_tuning/adam/`



\- `best\_parameters.csv`

\- `tuning\_results.csv`

\- `default\_reference.csv`

\- `fold\_definitions.csv`

\- `fold\_scores.csv`

\- `manifest.json`



Checkpoints remain local.



\## Next Step



Combine the results with the other four algorithms and

select one configuration per model and prediction horizon

before further evaluation.

