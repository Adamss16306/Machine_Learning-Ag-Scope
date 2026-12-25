# Forward Feature Selection
## 1. Objective

Evaluate the individual contribution of three additional
features to the compact six-feature combination.

## 2. Starting Feature Set

The compact feature set contains:

- `rsi_31`
- `distance_sma_36`
- `volatility_133`
- `volume_relative_31`
- `candle_body_1`
- `simple_return_93`

Each experiment adds exactly one feature while keeping
the remaining features and experimental settings unchanged.

## 3. Experiments

| Experiment | Added Feature | Total Features |
|---|---|---:|
| compact_plus_sma12 | distance_sma_12 | 7 |
| compact_plus_return12 | simple_return_12 | 7 |
| compact_plus_return133 | simple_return_133 | 7 |

All experiments used the original 2016–2020 screening period,
12-month rolling training windows, monthly testing blocks,
and three calendar-based prediction horizons.

Hyperparameter tuning was disabled.

## 4. Execution Summary

| Experiment | Fits | Predictions | Runtime (min) |
|---|---:|---:|---:|
| Compact + SMA 12 | 900 | 119,145 | 2.33 |
| Compact + Return 12 | 900 | 119,145 | 1.68 |
| Compact + Return 133 | 900 | 119,145 | 2.89 |
| Total | 2,700 | 357,435 | 6.90 |

All three experiments completed successfully.

Each experiment produced 15 pooled evaluations
and 75 yearly evaluations.

## 5. Overall Results

| Feature Set | Accuracy | Balanced Accuracy | ROC AUC | F1 |
|---|---:|---:|---:|---:|
| Compact | 52.26% | 52.22% | 0.5347 | 53.07% |
| Extended | 52.14% | 52.15% | 0.5296 | 52.82% |
| Compact + SMA 12 | 52.18% | 52.13% | 0.5318 | 53.10% |
| Compact + Return 12 | 52.42% | 52.36% | 0.5343 | 53.34% |
| Compact + Return 133 | 52.39% | 52.43% | 0.5338 | 52.86% |

Overall metrics are calculated by equally averaging
the pooled model-horizon evaluations.

## 6. Contribution of Additional Features

| Added Feature | BA Gain vs Compact (pp) |
|---|---:|
| distance_sma_12 | -0.09 |
| simple_return_12 | +0.15 |
| simple_return_133 | +0.22 |

Return 133 achieved the highest overall Balanced Accuracy.
Return 12 achieved the highest overall Accuracy and F1 score
among the compared feature sets.

The original compact set retained the highest overall ROC AUC.

## 7. Yearly Stability

| Year | Compact | + SMA 12 | + Return 12 | + Return 133 |
|---|---:|---:|---:|---:|
| 2016 | 51.90% | 52.17% | 52.44% | 51.95% |
| 2017 | 60.59% | 60.18% | 60.52% | 61.73% |
| 2018 | 48.03% | 47.75% | 48.12% | 47.57% |
| 2019 | 51.31% | 51.25% | 51.75% | 51.71% |
| 2020 | 46.61% | 46.71% | 46.37% | 47.04% |
| Mean | 51.69% | 51.61% | 51.84% | 52.00% |

The Return 133 combination achieved the highest mean yearly
Balanced Accuracy among these feature sets.

The Return 12 combination exceeded the Balanced Accuracy
baseline in 48 of 75 yearly model-horizon evaluations.

None of the new combinations consistently exceeded the
baseline across all five years for any model-horizon pair.

## 8. Best Individual Result

The strongest pooled model-horizon combination was:

- Feature set: Compact + Return 12
- Model: Decision Tree
- Prediction horizon: 30 days
- Balanced Accuracy: 56.38%
- Accuracy: 56.31%
- ROC AUC: 0.5638

## 9. Preliminary Selection

The primary candidate for subsequent experiments is:

- rsi_31
- distance_sma_36
- volatility_133
- volume_relative_31
- candle_body_1
- simple_return_93
- simple_return_133

Return 12 remains an alternative candidate.
Distance SMA 12 is assigned a lower priority.

These decisions are preliminary, not permanent exclusions.

## 10. Limitations

- Performance improvements are small.
- Statistical significance has not been established.
- All feature selection experiments used the same
  historical screening period.
- Model performance varied across years.
- Feature interactions require further investigation.
- Independent future performance has not been established.
- Hyperparameter optimization was not performed.

## 11. Conclusion

Adding Return 133 provided the strongest overall
Balanced Accuracy among the evaluated extensions.

Adding Return 12 also provided a small improvement and
the strongest individual model-horizon result.

Further feature selection and subsequent validation
are required before determining the final feature set.

**Experiment status: Forward selection round 1 completed.**



---

## 12. Forward Selection — Round 2

### Objective

Evaluate whether adding an eighth feature improves
the winning seven-feature combination from Round 1.

The starting feature set was `compact_plus_return133`,
with an overall Balanced Accuracy of 52.43%.

### Experiments

| Experiment | Added Feature | Total Features |
|---|---|---:|
| forward_r2_plus_return12 | simple_return_12 | 8 |
| forward_r2_plus_sma12 | distance_sma_12 | 8 |

All experimental settings remained unchanged.

### Execution Summary

| Experiment | Fits | Predictions | Runtime (min) |
|---|---:|---:|---:|
| Round 2 + Return 12 | 900 | 119,145 | 2.08 |
| Round 2 + SMA 12 | 900 | 119,145 | 3.55 |
| Total | 1,800 | 238,290 | 5.63 |

### Overall Results

| Feature Set | Accuracy | Balanced Accuracy | ROC AUC | F1 |
|---|---:|---:|---:|---:|
| Round 1 Winner | 52.39% | 52.43% | 0.5338 | 52.86% |
| Round 2 + Return 12 | 52.30% | 52.32% | 0.5316 | 52.86% |
| Round 2 + SMA 12 | 52.18% | 52.21% | 0.5312 | 52.65% |

Neither additional feature improved overall Balanced Accuracy.

### Yearly Stability

| Year | Round 1 Winner | + Return 12 | + SMA 12 |
|---|---:|---:|---:|
| 2016 | 51.95% | 51.59% | 52.04% |
| 2017 | 61.73% | 61.18% | 61.51% |
| 2018 | 47.57% | 47.47% | 47.24% |
| 2019 | 51.71% | 51.99% | 51.22% |
| 2020 | 47.04% | 47.34% | 47.01% |
| Mean | 52.00% | 51.91% | 51.80% |

All three combinations exceeded their baseline in
47 out of 75 yearly model-horizon evaluations.

None consistently exceeded the baseline across all
five years for any model-horizon combination.

### Final Forward Selection

The selected forward feature set contains:

- `rsi_31`
- `distance_sma_36`
- `volatility_133`
- `volume_relative_31`
- `candle_body_1`
- `simple_return_93`
- `simple_return_133`

### Total Execution

Across both forward selection rounds:

- Experiments: 5
- Model fits: 4,500
- Predictions: 595,725
- Total runtime: 12.53 minutes

### Conclusion

Forward selection stopped at seven features because
neither remaining candidate improved overall
Balanced Accuracy.

The selected combination is a screening-stage candidate,
not a final validated feature set.

Performance improvements were small, and statistical
significance was not established.

The selected combination will be compared against
the Backward Elimination winner before final validation.

**Status: Forward Feature Selection completed.**