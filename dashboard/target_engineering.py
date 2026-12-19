import numpy as np
import pandas as pd
from dashboard import HORIZONS

def add_targets(features, bars):
    result = features.copy()
    dates = pd.DatetimeIndex(bars["timestamp"])
    assert dates.is_monotonic_increasing and dates.is_unique
    close = bars["close"].to_numpy()
    current = dates.get_indexer(result["timestamp"])
    assert (current >= 0).all()
    selected = dates.take(current)
    for horizon in HORIZONS:
        offset = pd.Timedelta(days=horizon)
        later = dates.searchsorted(selected + offset, side="left")
        known = later < len(dates)
        labels = np.full(len(current), np.nan)
        labels[known] = (close[later[known]] > close[current[known]]).astype(int)
        ends = pd.Series(pd.NaT, index=result.index, dtype="datetime64[ns, UTC]")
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
    frame = features.rename(columns={
        f"label_{horizon}": "y",
        f"target_time_{horizon}": "target_time",
        f"previous_{horizon}": "previous",
    })
    frame = frame.loc[frame["y"].notna()].copy().reset_index(drop=True)
    frame["y"] = frame["y"].astype(int)
    assert frame["timestamp"].is_monotonic_increasing and frame["timestamp"].is_unique
    assert (frame["target_time"] >= frame["timestamp"] + pd.Timedelta(days=horizon)).all()
    return frame
