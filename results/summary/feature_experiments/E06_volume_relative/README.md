# E06 – Relative Volume Feature Experiment

## 1. Objective

Evaluate whether volume on a completed XAGUSD H4 candle, measured against recent volume, helps predict UP or DOWN over 1, 7 or 30 calendar days.

## 2. Feature Definition

For a lookback of `k` completed candles, including the current candle, compute

```text
L[t] = ln(1 + volume[t])
volume_relative_k[t] = L[t] - mean(L[t-k+1], ..., L[t])
```

Positive values indicate above-average log volume. Zero volume is valid. The first `k - 1` rows require history. The runner supplies 133 prior bars and removes them before training.

Tested periods were 6, 12, 18, 31, 36, 62 and 133 H4 bars.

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

- Training runtime reported by the runner was 18.38 minutes.
- All 6,300 fits completed across seven periods.
- The analysis validated 834,015 predictions and 105 pooled summaries across 21 input files.
- Each period produced 900 metric rows, 119,145 predictions, 15 pooled summaries and 75 yearly evaluations.
- All periods passed the checks for completeness, duplicates, binary labels, finite scores and alignment of test observations and targets with E00.

## 5. Overall Results

| Period | Balanced accuracy | Accuracy | ROC AUC | BA gain (pp) |
|---:|---:|---:|---:|---:|
| 31 | 50.26% | 50.58% | 0.4960 | +0.264 |
| 36 | 50.15% | 50.48% | 0.4947 | +0.150 |
| 133 | 50.10% | 50.44% | 0.4954 | +0.103 |
| 62 | 49.88% | 50.24% | 0.4910 | -0.117 |
| 6 | 49.87% | 50.23% | 0.4899 | -0.134 |
| 18 | 49.84% | 50.15% | 0.4927 | -0.157 |
| 12 | 49.81% | 50.13% | 0.4908 | -0.194 |

Period 31 led by 0.264 percentage points over the 50% Always Up BA. ROC AUC stayed below 0.5 for every period when averaged across models and horizons.

### Best period by model

| Model | Period | Balanced accuracy | Accuracy | ROC AUC | BA gain (pp) |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 31 | 50.21% | 50.27% | 0.5021 | +0.211 |
| Gaussian NB | 36 | 50.81% | 51.41% | 0.4846 | +0.806 |
| Random Forest | 31 | 50.21% | 50.27% | 0.5011 | +0.211 |
| SVM | 62 | 50.74% | 51.30% | 0.4963 | +0.742 |
| XGBoost | 36 | 49.59% | 49.91% | 0.4906 | -0.414 |

### Best period by horizon

| Horizon | Period | Balanced accuracy | Accuracy | ROC AUC | BA gain (pp) |
|---|---:|---:|---:|---:|---:|
| 1d | 36 | 50.57% | 51.03% | 0.5085 | +0.573 |
| 7d | 18 | 50.66% | 51.25% | 0.5026 | +0.662 |
| 30d | 31 | 49.94% | 49.86% | 0.4813 | -0.056 |

## 6. Best Period by Model and Horizon

| Model | Horizon | Period | Pooled BA | ROC AUC | Years above 50% BA |
|---|---:|---:|---:|---:|---:|
| Decision Tree | 1d | 36 | 50.67% | 0.5067 | 4/5 |
| Decision Tree | 7d | 18 | 50.23% | 0.5023 | 2/5 |
| Decision Tree | 30d | 31 | 50.11% | 0.5011 | 2/5 |
| Gaussian NB | 1d | 62 | 50.83% | 0.5102 | 3/5 |
| Gaussian NB | 7d | 36 | 51.39% | 0.4911 | 2/5 |
| Gaussian NB | 30d | 12 | 50.61% | 0.4482 | 1/5 |
| Random Forest | 1d | 36 | 50.67% | 0.5085 | 4/5 |
| Random Forest | 7d | 18 | 50.23% | 0.5094 | 2/5 |
| Random Forest | 30d | 31 | 50.11% | 0.4981 | 2/5 |
| SVM | 1d | 36 | 50.43% | 0.5072 | 3/5 |
| SVM | 7d | 18 | 51.76% | 0.5144 | 3/5 |
| SVM | 30d | 62 | 50.90% | 0.4773 | 2/5 |
| XGBoost | 1d | 36 | 50.55% | 0.5089 | 2/5 |
| XGBoost | 7d | 12 | 50.55% | 0.4966 | 2/5 |
| XGBoost | 30d | 133 | 48.81% | 0.4729 | 2/5 |

## 7. Yearly Stability and Key Findings

The analysis computed 525 yearly evaluations and 105 stability summaries. Each cell below averages BA across the 15 model–horizon pairs for a single year.

| Period | 2016 | 2017 | 2018 | 2019 | 2020 | Annual mean |
|---:|---:|---:|---:|---:|---:|---:|
| 31 | 44.51% | 51.59% | 48.87% | 50.23% | 51.17% | 49.27% |
| 133 | 44.37% | 51.49% | 48.62% | 49.66% | 51.94% | 49.22% |
| 36 | 44.65% | 51.28% | 48.48% | 50.77% | 50.49% | 49.13% |
| 62 | 44.58% | 50.46% | 48.58% | 49.55% | 51.49% | 48.93% |
| 6 | 43.02% | 51.44% | 49.20% | 49.46% | 51.29% | 48.88% |
| 18 | 44.04% | 50.87% | 48.71% | 50.22% | 50.35% | 48.84% |
| 12 | 43.94% | 51.55% | 48.23% | 49.85% | 50.34% | 48.78% |

- Period 31 averaged 49.27% across years. Pooling predictions weights observations within each class across the full screening period, while the annual mean gives each year equal weight.
- SVM with period 18 at 7 days led all individual combinations with 51.76% pooled BA. It exceeded 50% in three of five years and averaged 49.80% annually.
- At 1 day, Decision Tree and Random Forest with period 36 each exceeded 50% BA in four of five years. No combination exceeded 50% in all five.
- At 30 days, even the highest BA averaged across models was below 50%.

## 8. Preliminary Feature Selection

Prioritize 31 for overall performance, 36 for the one-day horizon and 18 for the seven-day horizon. Period 62 is a secondary candidate because it ranked first for SVM across horizons. Yearly stability provides supporting evidence. All periods remain eligible for later combination experiments.

## 9. Limitations

The small gains are subject to selection bias across multiple comparisons. Statistical significance has not been established. Overlapping prediction horizons can induce dependence between observations. These results cover individual screening only. Interactions and performance in later periods remain untested here.

## 10. Conclusion

Relative Volume showed weak standalone predictive performance. The strongest observed results warrant checking whether the feature contributes useful information in combination with other features.

**Experiment status — Screening completed. Feature combination and validation pending.**
