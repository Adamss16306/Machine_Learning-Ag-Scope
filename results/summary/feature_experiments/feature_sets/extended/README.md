# Extended Feature Set Experiment

## 1. Objective

Evaluate whether combining nine selected features improves
silver price direction classification compared with individual
feature screening results.

## 2. Selected Features

| Feature | Category |
|---|---|
| `rsi_31` | Momentum |
| `distance_sma_36` | Trend |
| `volatility_133` | Volatility |
| `distance_sma_12` | Short-term trend |
| `volume_relative_31` | Market activity |
| `candle_body_1` | Candle structure |
| `simple_return_93` | Price movement |
| `simple_return_12` | Short-term price movement |
| `simple_return_133` | Longer-term price movement |

Features were selected using individual screening performance
and Pearson and Spearman correlation analysis.

No selected pair exceeded the absolute correlation threshold
of 0.90 during the screening period.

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
| Random state | 42 |
| Hyperparameter tuning | Disabled |

Purged walk-forward evaluation was used, with preprocessing
fitted on training data only.

## 4. Execution Summary

- Selected features: 9
- Completed model fits: 900
- Total predictions: 119,145
- Pooled evaluations: 15
- Yearly evaluations: 75
- Runtime: 2.62 minutes
- Execution status: Completed

Result completeness and test sample alignment with the
original baseline were checked by the runner.

## 5. Overall Results

| Metric | RSI 31 | Extended Feature Set |
|---|---:|---:|
| Accuracy | 51.45% | 52.14% |
| Balanced Accuracy | 51.23% | 52.15% |
| ROC AUC | 0.5135 | 0.5296 |
| F1 Score | 53.58% | 52.82% |

Overall metrics are calculated by equally averaging pooled
model-horizon evaluations.

The Extended Feature Set achieved a Balanced Accuracy gain of
2.15 percentage points over the Always UP baseline and
approximately 0.91 percentage points over the highest-ranked
individual feature.

The overall F1 score decreased slightly.

## 6. Balanced Accuracy by Model and Horizon

| Model | 1 Day | 7 Days | 30 Days |
|---|---:|---:|---:|
| Decision Tree | 51.13% | 52.51% | 50.22% |
| Naive Bayes | 51.72% | 51.16% | 53.93% |
| Random Forest | 51.52% | 53.73% | 53.81% |
| SVM | 51.24% | 51.68% | 51.13% |
| XGBoost | 51.54% | 54.18% | 52.71% |

All 15 model-horizon combinations exceeded the pooled
Balanced Accuracy baseline of 50%.

The strongest combination was XGBoost for the 7-day horizon,
with Balanced Accuracy of 54.18% and ROC AUC of 0.5529.

## 7. Yearly Stability

| Year | Mean Balanced Accuracy |
|---|---:|
| 2016 | 51.93% |
| 2017 | 61.55% |
| 2018 | 47.63% |
| 2019 | 50.80% |
| 2020 | 46.95% |

| Model | Horizon | Years Above Baseline |
|---|---:|---:|
| XGBoost | 7d | 4/5 |
| Random Forest | 7d | 4/5 |
| Decision Tree | 7d | 4/5 |
| SVM | 7d | 4/5 |

The strongest annual performance occurred in 2017.
However, overall performance fell below the baseline
in 2018 and 2020.

No model-horizon combination exceeded the baseline in
all five screening years.

## 8. Key Findings

- Combining features improved overall screening performance.
- The 7-day horizon showed promising results for several models.
- Performance remains sensitive to changing market conditions.
- The highest individual feature result was not surpassed.
- The usefulness of each selected feature within the combination
  has not yet been established independently.

## 9. Limitations

- Hyperparameter optimization was not performed.
- Statistical significance has not been established.
- Feature selection and screening used the same historical period.
- The results do not constitute independent validation.
- Temporal dependence between overlapping prediction horizons
  must be considered when measuring uncertainty.
- Overall Accuracy remained below the average Always UP
  baseline Accuracy.

## 10. Conclusion

The Extended Feature Set improved overall Balanced Accuracy
and ROC AUC compared with individual feature screening.

However, predictive performance remains limited and varies
across years.

A direct comparison with the Compact Feature Set is required
before selecting the next experiment configuration.

**Experiment status: Completed — pending compact comparison,
feature elimination, and subsequent validation.**