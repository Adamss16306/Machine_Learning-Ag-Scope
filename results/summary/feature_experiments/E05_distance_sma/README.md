# E05 – Distance SMA Feature Experiment

## 1. Objective

Evaluate the standalone predictive ability of the relative distance
between the current closing price and its Simple Moving Average (SMA)
for forecasting silver price direction.

## 2. Feature Definition

Distance SMA measures how far the current closing price is from
its moving average, relative to that average.

```text
SMA_k = mean of the last k closing prices

distance_sma_k = (close_t - SMA_k) / SMA_k
```

The moving average includes the current completed candle and
previous historical candles.

Positive values indicate prices above the moving average.
Negative values indicate prices below the moving average.

Warm-up values remain missing before the rolling window is complete.

Tested periods: 6, 12, 18, 31, 36, 62, 93, and 133 bars.

Historical warm-up: 133 bars.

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

- Tested feature periods: 8
- Completed model fits: 7,200
- Generated predictions: 953,160
- Aggregated model evaluations: 120
- Yearly evaluations: 600
- Validated files: 24
- Total execution time: 43.68 minutes

All result validation checks passed, including completeness,
duplicate records, label validity, finite prediction scores,
and test sample alignment with the baseline.

## 5. Overall Results

| Period | Balanced Accuracy | Accuracy | ROC AUC |
|---:|---:|---:|---:|
| 36 | 50.82% | 51.10% | 0.5093 |
| 31 | 50.69% | 50.94% | 0.5066 |
| 62 | 50.35% | 50.58% | 0.5048 |
| 93 | 50.30% | 50.51% | 0.5017 |
| 12 | 50.27% | 50.56% | 0.5000 |
| 18 | 50.09% | 50.36% | 0.4977 |
| 133 | 50.00% | 50.29% | 0.4992 |
| 6 | 49.93% | 50.27% | 0.4941 |

Period 36 achieved the highest overall Balanced Accuracy,
with a gain of approximately 0.82 percentage points over
the Always UP baseline.

The overall ranking uses pooled Balanced Accuracy for each
model-horizon combination, averaged equally across models
and horizons.

## 6. Best Period by Model

| Model | Period | Balanced Accuracy |
|---|---:|---:|
| Decision Tree | 12 | 50.44% |
| Naive Bayes | 133 | 51.66% |
| Random Forest | 12 | 50.44% |
| SVM | 31 | 51.94% |
| XGBoost | 36 | 51.17% |

## 7. Best Period by Horizon

| Horizon | Period | Balanced Accuracy |
|---|---:|---:|
| 1 day | 62 | 51.06% |
| 7 days | 31 | 52.27% |
| 30 days | 133 | 51.18% |

## 8. Notable Individual Results

| Model | Horizon | Period | Balanced Accuracy | Years Above Baseline |
|---|---:|---:|---:|---:|
| Naive Bayes | 30d | 133 | 54.81% | 3/5 |
| Naive Bayes | 7d | 31 | 53.29% | 3/5 |
| Naive Bayes | 7d | 36 | 53.24% | 3/5 |
| SVM | 7d | 31 | 52.71% | 3/5 |
| XGBoost | 7d | 36 | 52.34% | 4/5 |
| SVM | 1d | 62 | 52.02% | 4/5 |
| Decision Tree | 1d | 93 | 51.62% | 5/5 |
| Random Forest | 1d | 93 | 51.60% | 5/5 |

## 9. Yearly Stability

Overall yearly Balanced Accuracy for period 36:

| Year | Balanced Accuracy |
|---:|---:|
| 2016 | 46.23% |
| 2017 | 54.47% |
| 2018 | 48.61% |
| 2019 | 50.29% |
| 2020 | 50.96% |

Mean yearly Balanced Accuracy: 50.11%.

Decision Tree and Random Forest with period 93 and the
1-day horizon exceeded the baseline in all five screening years.

Although Naive Bayes with period 133 and the 30-day horizon
achieved the strongest individual pooled result, its yearly
performance varied considerably.

Yearly stability is supplementary evidence and does not replace
the pooled ranking.

## 10. Key Findings

- Distance SMA demonstrated limited standalone predictive performance.
- Period 36 achieved the highest overall Balanced Accuracy.
- Period 31 performed best for the 7-day horizon.
- Longer periods showed useful results for selected models and
  prediction horizons.
- Period 133 achieved the strongest individual result with
  Naive Bayes for the 30-day horizon.
- No single period was consistently the best across all models,
  prediction horizons, and years.

## 11. Preliminary Feature Selection

Primary candidate periods: 31 and 36.

Additional candidates for model-specific experiments:
12, 62, 93, and 133.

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

Distance SMA provides limited standalone predictive information.
Periods 31 and 36 are the main candidates for subsequent feature
combination experiments, while other periods may provide
model-specific benefits.

Validation on the 2021–2023 period is deferred until
the feature screening and combination stages are completed.

**Experiment status: Screening completed — pending feature combination and validation.**