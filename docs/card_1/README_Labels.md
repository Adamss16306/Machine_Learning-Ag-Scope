# Card 1 — Label Generation

## Implementation

File: `src/target_engineering.py`

```python
add_targets(df, horizons=(1, 7, 30), bar_duration="4h")
```

The function expects completed candles with sorted, unique,
timezone-aware opening timestamps and valid closing prices.
It returns a copy without dropping rows.

## Label Definition

| Value | Meaning |
| --- | --- |
| `1` | Future close is higher than the current close |
| `0` | Future close is lower than or equal to the current close |
| `<NA>` | The required future outcome is unavailable |

## Calendar Timing

Dukascopy-node candle timestamps represent opening times.

For H4 data:

```python
decision_time = timestamp + pd.Timedelta("4h")
```

Each horizon is measured in calendar days from this nominal closing time.
The function selects the first available candle closing at or after
the requested time.

Timestamp searching handles weekends and gaps without assuming
a fixed number of rows per day. Gaps may extend the actual outcome time.
All times are normalized to UTC.

## Added Columns

- `decision_time`
- `label_1`, `label_7`, `label_30`
- `target_time_1`, `target_time_7`, `target_time_30`

Each target timestamp records when the selected outcome becomes known.

## Unknown Outcomes

Unknown labels remain missing, with `NaT` outcome timestamps.
They are not converted to class `0`.

After feature warm-up, the project dataset contains:

| Horizon | Unknown Labels |
| --- | --- |
| 1 day | 6 |
| 7 days | 30 |
| 30 days | 135 |

Training and evaluation must exclude unknown outcomes per horizon.

## Leakage Prevention

Labels and outcome timestamps must not be used as predictors.
The splitter must remove training rows whose outcomes were not known
before the next validation or test decision time.

Purging is performed by the splitting stage, not this function.

## Verification

Six target tests passed locally, including three horizon subtests.
Checks cover direction, ties, unknown outcomes, gaps, decision timing,
calendar horizons, input preservation, and chronological ordering.

## Reference

[dukascopy-node timestamp format](https://www.dukascopy-node.app/output-formats)