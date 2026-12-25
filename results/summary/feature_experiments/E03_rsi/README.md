# E03 – RSI Feature Experiment

## 1. Objective

Evaluate the standalone predictive ability of the Relative Strength
Index (RSI) for forecasting silver price direction across different
lookback periods, models, and prediction horizons.

## 2. Feature Definition

RSI measures the relative strength of positive and negative price
movements.

```text
change = close_t - close_(t-1)
gain = max(change, 0)
loss = max(-change, 0)

RSI = 100 * average_gain / (average_gain + average_loss)
```

Gains and losses are calculated using Wilder-style exponential
smoothing with `alpha = 1 / period`, `adjust=False`, and
`min_periods=period`, consistent with the original project definition.

Flat prices produce an RSI value of 50. Warm-up values remain missing
until sufficient historical observations are available.

Tested periods: 6, 12, 14, 18, 31, and 62 bars.

Historical warm-up: 620 bars.

## 3. Experimental Setup

| Parameter | Configuration |
|---|---|
| Asset | XAGUSD |
| Timeframe | H4 |
| Screening period | 2016–2020 |
| Training window | Rolling, 12 months |
| Testing window | 1 month |
| Monthly test blocks | 60 |
| Prediction horizons | 1, 7, and 30 calendar days |
| Models | NB, DT, RF, XGBoost, SVM |
| Baseline | Always UP |
| Primary metric | Balanced Accuracy |
| Secondary metric | ROC AUC |
| Random state | 42 |
| Hyperparameter tuning | Disabled |

Purged walk-forward validation was used with preprocessing fitted
on training data only.

## 4. Execution Summary

- Tested feature periods: 6
- Completed model fits: 5,400
- Generated predictions: 714,870
- Aggregated model evaluations: 90
- Yearly evaluations: 450
- Validated files: 18
- Total execution time: 24.33 minutes

All result validation checks passed, including completeness,
duplicate records, label validity, finite prediction scores,
and test sample alignment with the baseline.

## 5. Overall Results

| Period | Balanced Accuracy | Accuracy | ROC AUC |
|---:|---:|---:|---:|
| 31 | 51.23% | 51.45% | 0.5135 |
| 18 | 50.92% | 51.18% | 0.5097 |
| 14 | 50.64% | 50.91% | 0.5060 |
| 6 | 50.22% | 50.46% | 0.4979 |
| 12 | 50.21% | 50.49% | 0.5022 |
| 62 | 49.92% | 50.30% | 0.5010 |

Period 31 achieved the highest overall Balanced Accuracy,
with a gain of approximately 1.24 percentage points over
the Always UP baseline.

The overall ranking uses pooled Balanced Accuracy for each
model-horizon combination, averaged equally across models
and horizons.

## 6. Best Period by Model

| Model | Period | Balanced Accuracy |
|---|---:|---:|
| Decision Tree | 31 | 51.10% |
| Naive Bayes | 18 | 51.63% |
| Random Forest | 31 | 51.09% |
| SVM | 18 | 51.74% |
| XGBoost | 18 | 50.94% |

## 7. Best Period by Horizon

| Horizon | Period | Balanced Accuracy |
|---|---:|---:|
| 1 day | 31 | 51.23% |
| 7 days | 18 | 51.87% |
| 30 days | 31 | 51.59% |

## 8. Notable Individual Results

| Model | Horizon | Period | Balanced Accuracy | Years Above Baseline |
|---|---:|---:|---:|---:|
| Naive Bayes | 7d | 6 | 53.29% | 3/5 |
| Naive Bayes | 30d | 62 | 53.00% | 3/5 |
| SVM | 30d | 31 | 52.92% | 2/5 |
| SVM | 7d | 12 | 52.71% | 3/5 |
| XGBoost | 7d | 18 | 52.07% | 4/5 |
| Decision Tree | 1d | 31 | 51.19% | 5/5 |
| Random Forest | 1d | 31 | 51.19% | 5/5 |

## 9. Yearly Stability

Overall yearly Balanced Accuracy for period 31:

| Year | Balanced Accuracy |
|---:|---:|
| 2016 | 47.09% |
| 2017 | 53.55% |
| 2018 | 47.45% |
| 2019 | 51.52% |
| 2020 | 53.59% |

Mean yearly Balanced Accuracy: 50.64%.

Decision Tree and Random Forest with period 31 and the
1-day horizon exceeded the baseline in all five screening years.

Yearly stability is supplementary evidence and does not replace
the pooled ranking.

## 10. Key Findings

- RSI demonstrated limited standalone predictive performance.
- Period 31 achieved the highest overall Balanced Accuracy.
- Period 18 performed best for the 7-day horizon.
- The original period 14 was outperformed by periods 31 and 18
  in the overall screening ranking.
- Performance varied across models, horizons, and years.
- The strongest individual results were not consistently superior
  across all screening years.

## 11. Preliminary Feature Selection

Primary candidate periods: 18 and 31.

Additional candidates for model-specific experiments: 6, 12, and 62.

These candidates are preliminary and should be evaluated during
subsequent feature combination experiments. Other periods are
not permanently excluded.

## 12. Limitations

- Statistical significance has not been established.
- Selecting periods from multiple experiments introduces
  selection bias.
- Hyperparameter optimization was not performed.
- Interactions with other features remain untested.
- Screening performance does not guarantee future performance.
- Previously examined historical periods cannot be considered
  completely independent holdout datasets.

## 13. Conclusion

RSI provides limited standalone predictive information.
Periods 31 and 18 are the main candidates for subsequent
feature combination and validation experiments.

Validation on the 2021–2023 period is deferred until
the feature screening and combination stages are completed.

**Experiment status: Screening completed — pending feature combination and validation.**