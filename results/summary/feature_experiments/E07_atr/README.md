# E07 – Average True Range Feature Experiment

## 1. Objective

Evaluate whether the recent price range relative to the closing price helps predict XAGUSD direction over 1, 7 or 30 calendar days.

## 2. Feature Definition

For each completed H4 candle, true range accounts for both the current high–low range and gaps from the previous close. The experiment uses the project's Wilder-style exponential smoothing and divides the smoothed range by the current close.

```text
TR[t] = max(high[t] - low[t], abs(high[t] - close[t-1]), abs(low[t] - close[t-1]))
A[0]  = TR[0] = high[0] - low[0]
A[t]  = (1 - 1/k) * A[t-1] + TR[t] / k
atr_k[t] = A[t] / close[t]
```

The smoothing uses `alpha=1/k`, `adjust=False` and `min_periods=k`. The first value appears after k completed candles. The runner supplies 1,330 historical bars to reduce initialization effects and removes them before training. Positive closing prices prevent division by zero.

Tested periods were 6, 12, 14, 18, 31, 36, 62 and 133 H4 bars.

## 3. Experimental Setup

| Parameter | Configuration |
|---|---|
| Data | XAGUSD H4 OHLCV |
| Training start | January 1, 2015 |
| Screening | January 2016 through December 2020 |
| Validation | Purged walk-forward, rolling 12-month training window |
| Test blocks | 60 monthly blocks, one-month step |
| Models | Gaussian NB, Decision Tree, Random Forest, XGBoost, SVM |
| Inputs | One feature and one period per fit, preprocessing fitted on training data only |
| Baseline | E00 Always Up, rolling windows |
| Random state | 42 |
| Hyperparameter tuning | Disabled |

For each model and horizon, the runner pools predictions across all 60 blocks before computing accuracy, precision, recall, F1, balanced accuracy (BA) and ROC AUC. Overall scores give equal weight to the 15 model–horizon pairs. Ranking favors higher BA, then higher ROC AUC, then shorter lookback.

## 4. Execution Summary

- Training runtime reported by the runner was 13.19 minutes.
- All 7,200 fits completed across eight periods.
- The analysis validated 953,160 predictions and 120 pooled summaries across 24 input files.
- Each period produced 900 metric rows, 119,145 predictions, 15 pooled summaries and 75 yearly evaluations.
- All periods passed the checks for completeness, duplicates, binary labels, finite scores and alignment of test observations and targets with E00.

## 5. Overall Results

| Period | Balanced accuracy | Accuracy | ROC AUC | BA gain (pp) |
|---:|---:|---:|---:|---:|
| 133 | 49.93% | 50.00% | 0.5005 | -0.070 |
| 6 | 48.88% | 49.09% | 0.4806 | -1.118 |
| 14 | 48.72% | 48.91% | 0.4806 | -1.279 |
| 12 | 48.59% | 48.79% | 0.4783 | -1.405 |
| 62 | 48.52% | 48.71% | 0.4829 | -1.480 |
| 18 | 48.40% | 48.63% | 0.4764 | -1.596 |
| 36 | 48.21% | 48.49% | 0.4799 | -1.790 |
| 31 | 48.09% | 48.37% | 0.4750 | -1.910 |

Period 133 ranked first overall and for each of the five models when averaged across horizons. Its BA was 0.070 percentage points below the 50% Always Up baseline. No period exceeded 50% overall.

### Best period by model

| Model | Period | Balanced accuracy | Accuracy | ROC AUC | BA gain (pp) |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 133 | 50.03% | 50.14% | 0.5003 | +0.027 |
| Gaussian NB | 133 | 49.76% | 49.83% | 0.4946 | -0.238 |
| Random Forest | 133 | 50.03% | 50.14% | 0.5021 | +0.027 |
| SVM | 133 | 50.48% | 50.52% | 0.5058 | +0.479 |
| XGBoost | 133 | 49.35% | 49.37% | 0.4998 | -0.648 |

### Best period by horizon

| Horizon | Period | Balanced accuracy | Accuracy | ROC AUC | BA gain (pp) |
|---|---:|---:|---:|---:|---:|
| 1d | 6 | 49.98% | 50.42% | 0.5007 | -0.023 |
| 7d | 133 | 50.73% | 50.95% | 0.5073 | +0.734 |
| 30d | 133 | 49.27% | 49.15% | 0.5004 | -0.726 |

## 6. Best Period by Model and Horizon

| Model | Horizon | Period | Pooled BA | ROC AUC | Years above 50% BA |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 1d | 6 | 50.42% | 0.5042 | 3/5 |
| Decision Tree | 7d | 62 | 50.76% | 0.5076 | 3/5 |
| Decision Tree | 30d | 133 | 49.63% | 0.4963 | 3/5 |
| Gaussian NB | 1d | 62 | 50.63% | 0.5050 | 2/5 |
| Gaussian NB | 7d | 12 | 51.32% | 0.4956 | 2/5 |
| Gaussian NB | 30d | 133 | 47.53% | 0.4745 | 2/5 |
| Random Forest | 1d | 6 | 50.42% | 0.5048 | 3/5 |
| Random Forest | 7d | 62 | 50.76% | 0.5093 | 3/5 |
| Random Forest | 30d | 133 | 49.63% | 0.4979 | 3/5 |
| SVM | 1d | 133 | 50.05% | 0.4934 | 2/5 |
| SVM | 7d | 133 | 49.96% | 0.4940 | 3/5 |
| SVM | 30d | 133 | 51.42% | 0.5301 | 2/5 |
| XGBoost | 1d | 36 | 49.98% | 0.4923 | 3/5 |
| XGBoost | 7d | 133 | 51.15% | 0.5166 | 3/5 |
| XGBoost | 30d | 133 | 48.15% | 0.5033 | 3/5 |

## 7. Yearly Stability and Key Findings

The analysis computed 600 yearly evaluations and 120 stability summaries. Each yearly column averages BA across the 15 model–horizon pairs. The annual mean gives each year equal weight, while the primary ranking pools predictions across the screening period for each pair.

| Period | 2016 | 2017 | 2018 | 2019 | 2020 | Annual mean |
|---:|---:|---:|---:|---:|---:|---:|
| 133 | 43.67% | 50.83% | 53.51% | 51.11% | 46.24% | 49.07% |
| 6 | 45.94% | 50.60% | 47.42% | 49.97% | 46.95% | 48.18% |
| 14 | 45.94% | 52.17% | 47.45% | 48.72% | 45.88% | 48.03% |
| 12 | 45.91% | 51.13% | 47.16% | 49.96% | 45.31% | 47.89% |
| 62 | 43.42% | 51.31% | 48.83% | 53.07% | 42.58% | 47.84% |
| 18 | 46.11% | 51.67% | 46.83% | 48.85% | 45.14% | 47.72% |
| 36 | 44.53% | 51.64% | 47.03% | 49.77% | 44.95% | 47.59% |
| 31 | 44.73% | 50.76% | 47.30% | 49.40% | 45.02% | 47.44% |

- The seven-day horizon was the only horizon where any period exceeded 50% BA on average across models. Period 133 reached 50.73%.
- SVM at 30 days with period 133 had the highest individual pooled BA at 51.42%. Its annual BA ranged from 36.11% in 2016 to 63.64% in 2018. It exceeded 50% in two of five years and averaged 49.73% annually.
- Decision Tree and Random Forest at seven days with period 36 each exceeded 50% in four of five years, with 50.71% pooled BA. No combination exceeded the baseline in all five years.

## 8. Preliminary Feature Selection

Period 133 is the primary candidate for later combination experiments because it ranked first across all five models. Periods 6 and 12 are secondary candidates for the one-day horizon and seven-day Gaussian NB, respectively. For seven-day tree models, period 62 led on pooled BA and period 36 showed more years above baseline. Yearly stability provides supplementary evidence. All periods remain eligible.

## 9. Limitations

Selecting the strongest results across 120 combinations introduces selection bias. Overlapping horizons can make observations dependent. Statistical significance has not been established. The experiment covers individual screening only and leaves interactions and later periods for future evaluation.

## 10. Conclusion

Normalized ATR showed little standalone evidence of predictive value across models and horizons. Its stronger seven-day results and variable performance across years warrant caution when considering it for combined models.

**Experiment status — Screening completed. Feature combination and validation pending.**
