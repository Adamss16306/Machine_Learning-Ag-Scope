import numpy as np
import pandas as pd

from src import HORIZONS


def add_targets(features, bars):
    """Label each feature row using the first close at or after each horizon."""
    result = features.copy()
    dates = pd.DatetimeIndex(bars["timestamp"])
    if dates.hasnans or not dates.is_monotonic_increasing or not dates.is_unique:
        raise ValueError("Bar timestamps must be present, unique, and sorted.")
    close = bars["close"].to_numpy()
    current = dates.get_indexer(result["timestamp"])
    if (current < 0).any():
        raise ValueError("Every feature timestamp must match a bar timestamp.")
    selected = dates.take(current)
    for horizon in HORIZONS:
        offset = pd.Timedelta(days=horizon)
        later = dates.searchsorted(selected + offset, side="left")
        known = later < len(dates)
        labels = np.full(len(current), np.nan)
        labels[known] = (close[later[known]] > close[current[known]]).astype(int)
        ends = pd.Series(pd.NaT, index=result.index, dtype=dates.dtype)
        ends.loc[known] = dates.take(later[known])
        result[f"target_time_{horizon}"] = ends
        result[f"label_{horizon}"] = labels

        earlier = dates.searchsorted(selected - offset, side="right") - 1
        available = earlier >= 0
        previous = np.full(len(current), np.nan)
        previous[available] = (close[current[available]] > close[earlier[available]]).astype(int)
        result[f"previous_{horizon}"] = previous
    return result


def horizon_frame(features, horizon):
    """Select rows eligible for training and evaluation at one horizon."""
    frame = features.rename(columns={
        f"label_{horizon}": "y",
        f"target_time_{horizon}": "target_time",
        f"previous_{horizon}": "previous",
    })
    frame = frame.loc[frame["y"].notna()].copy().reset_index(drop=True)
    frame["y"] = frame["y"].astype(int)
    if not frame["timestamp"].is_monotonic_increasing or not frame["timestamp"].is_unique:
        raise ValueError("Feature timestamps must be unique and sorted.")
    minimum_target_time = frame["timestamp"] + pd.Timedelta(days=horizon)
    if not frame["target_time"].ge(minimum_target_time).all():
        raise ValueError(f"Target timestamps must be at least {horizon} days after their features.")
    return frame
