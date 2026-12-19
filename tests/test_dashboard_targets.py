import numpy as np
import pandas as pd
from dashboard.target_engineering import add_targets, horizon_frame
from dashboard.feature_engineering import FEATURES, build_features

def test_calendar_horizon_weekend_and_equal_prices():
    dates=pd.to_datetime(["2020-01-03 20:00", "2020-01-05 20:00", "2020-01-06 00:00"], utc=True)
    bars=pd.DataFrame({"timestamp":dates,"close":[10.,10.,11.]})
    labeled=add_targets(bars[["timestamp"]],bars)
    assert labeled.loc[0,"target_time_1"] == dates[1]
    assert labeled.loc[0,"label_1"] == 0
    assert pd.isna(labeled.loc[2,"label_1"])
    assert labeled["label_30"].isna().all()
    assert horizon_frame(labeled,1).y.tolist() == [0]

def test_features_are_causal():
    n=100
    dates=pd.date_range("2020-01-01",periods=n,freq="4h",tz="UTC")
    close=20+np.arange(n)*.01
    bars=pd.DataFrame({"timestamp":dates,"open":close,"low":close-.1,"high":close+.1,"close":close,"volume":100.})
    first=build_features(bars.iloc[:80])
    long=build_features(bars)
    pd.testing.assert_frame_equal(first,long.iloc[:len(first)].reset_index(drop=True))
    assert first.columns.tolist()==["timestamp",*FEATURES]
