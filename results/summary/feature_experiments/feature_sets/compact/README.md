# Compact feature set — XAGUSD H4

The six inputs together reached **52.22% balanced accuracy (BA)**, 2.22 percentage points above Always UP. The gain varied substantially across years.

## Design

The shared runner at `f23c364` used `rsi_31`, `distance_sma_36`, `volatility_133`, `volume_relative_31`, `candle_body_1` and `simple_return_93` together for every model and horizon.

Each of 60 monthly test blocks in 2016–2020 used a rolling 12-month training window. Training began in January 2015. The splitter purged labels whose outcomes reached the test boundary. Each pipeline fitted preprocessing on training data only. The random seed was 42 and tuning was disabled.

The run took 2.56 minutes. All 900 fits completed. Every model matched the rolling E00 observations and labels across 7,990 one-day, 7,972 seven-day and 7,867 thirty-day cases. This produced 119,145 predictions, 15 pooled evaluations and 75 yearly evaluations.

## Pooled results

Metrics use pooled predictions for each model and calendar horizon. Averages weight model–horizon pairs equally. F1 measures the UP class.

| Group | BA | Accuracy | UP F1 | ROC AUC |
|---|---:|---:|---:|---:|
| Always UP (E00) | 50.00% | 52.67% | 0.6899 | 0.5000 |
| **Compact overall** | **52.22%** | **52.26%** | **0.5307** | **0.5347** |
| 1 day | 51.38% | 51.61% | 0.5471 | 0.5185 |
| 7 days | 52.36% | 52.42% | 0.5473 | 0.5340 |
| 30 days | 52.90% | 52.74% | 0.4977 | 0.5516 |

Compact improved BA and ROC AUC. Always UP had higher accuracy and UP F1 because it predicted every positive case correctly while missing every negative case.

Decision Tree led on mean BA (53.26%), followed by XGBoost (52.84%) and Random Forest (52.60%). At 30 days, Decision Tree had the highest individual BA (55.06%) and XGBoost had the highest ROC AUC (0.5785).

## Stability and limitations

| Decision year | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---:|---:|---:|---:|---:|
| Mean BA | 51.90% | 60.59% | 48.03% | 51.31% | 46.61% |

Decision Tree at seven days exceeded 50% BA in all five years and reached 53.02% pooled BA. Across all pairs, dropping 2017 test predictions in a post hoc sensitivity check reduced pooled mean BA to 50.06% without refitting. The same years informed feature screening. These results establish neither statistical significance nor performance on later data.

Fifteen monthly blocks at 30 days contained a single class. BA and ROC AUC are undefined for those 75 model evaluations. Their predictions remain in the complete pooled and yearly evaluations.

## Reproduction

Run from a clean checkout of `f23c364` with Python 3.12 and the project dependencies. The runner protects existing results. Raw predictions stay local.

```powershell
python -m pytest tests/test_feature_experiments.py tests/test_feature_sets.py -q
python -m src.feature_experiments.feature_set_runner --feature-set compact
```
