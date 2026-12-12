import numpy as np
import pandas as pd


CATEGORICAL = ["hour", "day_of_week"]
NUMERIC = [
    "return_0", "return_lag_1", "return_lag_3", "return_lag_6",
    "sma_12_ratio", "sma_36_ratio", "distance_sma_12", "distance_sma_36",
    "rsi_14", "macd", "macd_signal", "atr_14", "volatility_36",
    "bollinger_position", "log_volume", "volume_relative_36",
]
FEATURES = NUMERIC + CATEGORICAL


def build_features(bars):
    """Build predictors from the current bar and its history."""
    timestamps = pd.DatetimeIndex(bars["timestamp"])
    if timestamps.hasnans or not timestamps.is_monotonic_increasing or not timestamps.is_unique:
        raise ValueError("Bar timestamps must be present, unique, and sorted.")
    bars = bars.reset_index(drop=True)
    close = bars["close"]
    high = bars["high"]
    low = bars["low"]
    log_return = np.log(close).diff()
    sma12 = close.rolling(12).mean()
    sma36 = close.rolling(36).mean()
    std36 = close.rolling(36).std(ddof=0)
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rsi = (100 * gain / (gain + loss)).mask((gain + loss).eq(0), 50)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    macd = ema12 - ema26
    true_range = pd.concat([
        high - low, (high - close.shift()).abs(), (low - close.shift()).abs(),
    ], axis=1).max(axis=1)
    log_volume = np.log1p(bars["volume"])
    volume_mean = log_volume.rolling(36, min_periods=12).mean()

    result = pd.DataFrame({
        "timestamp": bars["timestamp"],
        "return_0": log_return,
        "return_lag_1": log_return.shift(1),
        "return_lag_3": log_return.shift(3),
        "return_lag_6": log_return.shift(6),
        "sma_12_ratio": sma12 / close,
        "sma_36_ratio": sma36 / close,
        "distance_sma_12": (close - sma12) / sma12,
        "distance_sma_36": (close - sma36) / sma36,
        "rsi_14": rsi,
        "macd": macd / close,
        "macd_signal": macd.ewm(span=9, adjust=False, min_periods=9).mean() / close,
        "atr_14": true_range.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / close,
        "volatility_36": log_return.rolling(36).std(ddof=0),
        "bollinger_position": (0.5 + (close - sma36) / (4 * std36)).mask(std36.eq(0), 0.5),
        "log_volume": log_volume,
        "volume_relative_36": log_volume - volume_mean,
        "hour": bars["timestamp"].dt.hour.astype(str),
        "day_of_week": bars["timestamp"].dt.dayofweek.astype(str),
    })
    # A 36-return window requires 37 closes.
    return result.loc[:, ["timestamp", *FEATURES]].iloc[36:].reset_index(drop=True)
