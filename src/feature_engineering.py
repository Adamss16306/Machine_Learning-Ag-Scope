"""Build features from completed H4 candles and their past history."""

import numpy as np
import pandas as pd


# Keep explicit feature lists so labels and future timestamps stay out of X.
NUMERIC = [
    "return_0",
    "return_lag_1",
    "return_lag_3",
    "return_lag_6",
    "sma_12_ratio",
    "sma_36_ratio",
    "distance_sma_12",
    "distance_sma_36",
    "rsi_14",
    "macd",
    "macd_signal",
    "atr_14",
    "volatility_36",
    "bollinger_position",
    "log_volume",
    "volume_relative_36",
]

CATEGORICAL = ["hour", "day_of_week"]

FEATURES = NUMERIC + CATEGORICAL
WARMUP_BARS = 36


def build_features(df, *, bar_duration="4h"):
    """Return candle data and features after removing the first 36 rows.

    Expects cleaned, completed candles with timezone-aware opening times.
    Uses no future rows and fits no scaling, encoding, or imputation.
    """

    required = [
        "timestamp", "open", "high",
        "low", "close", "volume",
    ]

    missing = set(required) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {sorted(missing)}"
        )

    if len(df) <= WARMUP_BARS:
        raise ValueError(
            "Feature generation needs more than 36 completed bars."
        )

    if not isinstance(df["timestamp"].dtype, pd.DatetimeTZDtype):
        raise ValueError(
            "Use timezone-aware datetimes from load_data first."
        )

    duration = pd.Timedelta(bar_duration)

    if pd.isna(duration) or duration <= pd.Timedelta(0):
        raise ValueError(
            "bar_duration must be a positive fixed duration."
        )

    # Preserve the original data and use UTC for time-based features.
    result = df.copy()
    result["timestamp"] = result["timestamp"].dt.tz_convert("UTC")

    times = result["timestamp"]

    if (
        times.isna().any()
        or not times.is_monotonic_increasing
        or not times.is_unique
    ):
        raise ValueError(
            "Timestamps must be present, sorted, and unique."
        )

    # Reject invalid inputs instead of filling them from future rows.
    price_columns = ["open", "high", "low", "close"]

    values = result[price_columns + ["volume"]].apply(
        pd.to_numeric, errors="raise"
    )

    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("OHLCV values must be finite.")

    if (
        (values[price_columns] <= 0).any().any()
        or (values["volume"] < 0).any()
    ):
        raise ValueError(
            "Prices must be positive and volume nonnegative."
        )

    if (
        (
            values["high"]
            < values[["open", "low", "close"]].max(axis=1)
        ).any()
        or (
            values["low"]
            > values[["open", "high", "close"]].min(axis=1)
        ).any()
    ):
        raise ValueError("Invalid OHLC price relationships.")

    close = values["close"]
    high = values["high"]
    low = values["low"]

    # Current candle information becomes available at its closing time.
    result["decision_time"] = result["timestamp"] + duration

    # Log returns describe relative price changes.
    log_return = np.log(close).diff()
    result["return_0"] = log_return

    for lag in (1, 3, 6):
        result[f"return_lag_{lag}"] = log_return.shift(lag)

    # Each window contains the current completed bar and earlier bars.
    sma_12 = close.rolling(12, min_periods=12).mean()
    sma_36 = close.rolling(36, min_periods=36).mean()

    for window, average in ((12, sma_12), (36, sma_36)):
        result[f"sma_{window}_ratio"] = average / close

        result[f"distance_sma_{window}"] = (
            close - average
        ) / average

    # RSI uses exponential smoothing with alpha=1/14.
    change = close.diff()

    gain = change.clip(lower=0).ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    loss = (-change.clip(upper=0)).ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean()

    movement = gain + loss

    # Flat prices have no directional momentum, so use RSI=50.
    result["rsi_14"] = (
        100 * gain / movement.mask(movement.eq(0))
    ).mask(movement.eq(0), 50)

    # Divide MACD values by price to express them relative to price level.
    ema_12 = close.ewm(
        span=12, adjust=False, min_periods=12
    ).mean()

    ema_26 = close.ewm(
        span=26, adjust=False, min_periods=26
    ).mean()

    macd = ema_12 - ema_26

    result["macd"] = macd / close

    result["macd_signal"] = macd.ewm(
        span=9, adjust=False, min_periods=9
    ).mean() / close

    # True range also accounts for gaps from the previous close.
    previous_close = close.shift(1)

    true_range = pd.concat(
        [
            high - low,
            (high - previous_close).abs(),
            (low - previous_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    result["atr_14"] = true_range.ewm(
        alpha=1 / 14,
        adjust=False,
        min_periods=14,
    ).mean() / close

    result["volatility_36"] = log_return.rolling(
        36, min_periods=36
    ).std(ddof=0)

    # Bollinger position uses a band width of two standard deviations.
    std_36 = close.rolling(
        36, min_periods=36
    ).std(ddof=0)

    position = 0.5 + (
        (close - sma_36)
        / (4 * std_36.mask(std_36.eq(0)))
    )

    # A flat window is placed in the middle of the band.
    result["bollinger_position"] = position.mask(
        std_36.eq(0), 0.5
    )

    # log1p supports zero volume and reduces the effect of large values.
    log_volume = np.log1p(values["volume"])

    result["log_volume"] = log_volume

    result["volume_relative_36"] = (
        log_volume
        - log_volume.rolling(36, min_periods=36).mean()
    )

    # Calendar features describe the prediction time in UTC.
    result["hour"] = (
        result["decision_time"].dt.hour.astype(str)
    )

    result["day_of_week"] = (
        result["decision_time"].dt.day_of_week.astype(str)
    )

    # A 36-return window needs 37 closes.
    result = result.iloc[WARMUP_BARS:].copy()

    if not np.isfinite(
        result[NUMERIC].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite features remain after the warm-up period."
        )

    return result.reset_index(drop=True)