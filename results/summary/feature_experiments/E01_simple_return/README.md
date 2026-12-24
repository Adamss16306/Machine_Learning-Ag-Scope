# E01 – Simple Return Feature Experiment

## 1. Objective

Evaluate the predictive ability of Simple Return as an individual feature for forecasting silver price direction across different lookback periods, machine learning models, and prediction horizons.

## 2. Feature Definition

Simple Return measures the relative change in closing price over a specified number of historical bars.

`simple_return_k = close_t / close_(t-k) - 1`

Tested periods: 1, 2, 3, 6, 12, 18, 31, 62, 93, 124, and 133 bars.

## 3. Experimental Setup

| Parameter | Configuration |
|---|---|
| Asset | XAGUSD |
| Timeframe | H4 |
| Screening period | 2016–2020 |
| Training window | Rolling, 12 months |
| Testing window | 1 month |
| Monthly test blocks | 60 |
| Prediction horizons | 1, 7, and 30 days |
| Models | NB, DT, RF, XGBoost, SVM |
| Baseline | Always UP |
| Primary metric | Balanced Accuracy |
| Secondary metric | ROC AUC |
| Random state | 42 |
| Hyperparameter tuning | Disabled |

## 4. Execution Summary

- Tested feature periods: 11
- Completed model fits: 9,900
- Generated predictions: 1,310,595
- Aggregated model evaluations: 165
- Total execution time: 29.43 minutes

Result completeness, duplicate records, label validity, and test sample alignment with the baseline were checked successfully.

## 5. Overall Results

| Period | Balanced Accuracy |
|---:|---:|
| 31 | 50.35% |
| 93 | 50.18% |
| 18 | 50.14% |
| 12 | 50.13% |
| 133 | 50.01% |
| 62 | 49.97% |
| 124 | 49.82% |
| 3 | 49.73% |
| 1 | 49.72% |
| 6 | 49.65% |
| 2 | 49.53% |

The overall ranking uses pooled Balanced Accuracy for each model-horizon combination, averaged equally across models and horizons.

## 6. Notable Individual Results

| Model | Horizon | Period | Balanced Accuracy | Years Above Baseline |
|---|---:|---:|---:|---:|
| Naive Bayes | 7d | 18 | 53.70% | 3/5 |
| Naive Bayes | 30d | 133 | 53.14% | 2/5 |
| SVM | 7d | 31 | 52.86% | 4/5 |
| XGBoost | 7d | 124 | 51.99% | 4/5 |
| Decision Tree | 1d | 62 | 51.72% | 5/5 |
| Random Forest | 1d | 62 | 51.72% | 5/5 |

## 7. Key Findings

- Simple Return demonstrated limited standalone predictive performance.
- Period 31 achieved the highest overall Balanced Accuracy.
- Medium and longer lookback periods generally performed better than very short periods.
- Performance varied across models, prediction horizons, and years.
- Decision Tree and Random Forest with period 62 achieved above-baseline Balanced Accuracy in all five screening years.
- All tested periods achieved mean annual Balanced Accuracy below 50% when averaged across models and horizons.

## 8. Preliminary Feature Selection

Priority candidate periods for subsequent feature combination experiments:

18, 31, 62, 93, 124, and 133.

These candidates were identified based on overall performance, model-specific performance, and yearly stability. Other periods are not permanently excluded.

## 9. Limitations

- Statistical significance has not been established.
- Selecting the best-performing configurations from multiple experiments introduces selection bias.
- Performance during the screening period does not guarantee future predictive performance.
- Hyperparameter optimization was not performed.
- Potential interactions with other features remain untested.
- Previously examined historical periods cannot be considered completely independent holdout datasets.

## 10. Conclusion

Simple Return provides limited standalone predictive information for silver price direction forecasting. However, selected periods demonstrated promising results for specific models and prediction horizons.

The feature will remain a candidate for subsequent feature combination and selection experiments.

Validation on the 2021–2023 period is deferred until the feature screening and combination stages are completed.

**Experiment status: Screening completed — pending feature combination and validation.**