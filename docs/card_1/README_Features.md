# Card 1 — Feature Engineering

## Implementation

File: `src/feature_engineering.py`

```python
build_features(df, bar_duration="4h")
```

The function expects cleaned, completed candles in chronological order.
It preserves the original input and returns candle data plus features,
after removing the warm-up rows.

## Features

| Group | Columns |
| --- | --- |
| Log returns | `return_0`, `return_lag_1`, `return_lag_3`, `return_lag_6` |
| Moving-average ratios | `sma_12_ratio`, `sma_36_ratio` |
| Distance from averages | `distance_sma_12`, `distance_sma_36` |
| Momentum | `rsi_14`, `macd`, `macd_signal` |
| Volatility | `atr_14`, `volatility_36` |
| Band position | `bollinger_position` |
| Provider activity | `log_volume`, `volume_relative_36` |
| Calendar | `hour`, `day_of_week` |

The module defines 16 numerical and 2 categorical predictors.

## Calculation Notes

- Rolling windows count observed candles, not calendar days.
- Returns use natural logarithmic price changes.
- MACD, its signal, and ATR are divided by current price.
- RSI and ATR use exponential smoothing with `alpha=1/14`,
  initialized using pandas' recursive convention.
- Flat prices produce RSI=50 and Bollinger position=0.5.
- Bollinger position is not clipped to 0–1.
- Relative volume is current log-volume minus its rolling mean.
- Calendar features use the UTC decision time.

## Warm-Up and Invalid Data

The first 36 rows are removed because 36 log returns require 37 closes.

No backward filling or future-based imputation is used.
Invalid inputs or non-finite features after warm-up raise an error.

## Model Inputs

Select predictors explicitly:

```python
X = data[FEATURES]
```

The output also contains raw columns and metadata.
Do not automatically use every column as a predictor.

Scaling, encoding, and learned imputation must be fitted within
training folds.

## Verified Dataset Results

| Check | Result |
| --- | --- |
| Rows before warm-up | 19,064 |
| Rows after warm-up | 19,028 |
| Missing feature values | 0 |
| All numerical features finite | True |

The combined features-and-labels dataset was saved successfully to
`data/processed/xagusd_h4_features.csv`.

Unknown labels are stored as empty CSV fields and must remain missing
when the file is loaded.

## Verification

Six feature tests passed locally. They check warm-up, schema,
returns and lags, flat prices, zero volume, calendar timing,
input preservation, and compatibility with label generation.

Changing or removing future observations left earlier features
unchanged in the causality test.

The final combined test run passed without warnings.