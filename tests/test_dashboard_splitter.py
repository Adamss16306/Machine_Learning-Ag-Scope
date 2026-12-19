import numpy as np
import pandas as pd
from dashboard.data_splitter import course_split, expanding_cv, schedule

def test_chronological_and_purged():
    dates=pd.date_range("2018-01-01",periods=1000,freq="4h",tz="UTC")
    frame=pd.DataFrame({"timestamp":dates,"target_time":dates+pd.Timedelta(days=2),"y":np.arange(len(dates))%2})
    train,test,removed=course_split(frame)
    assert len(test)==300 and removed>0
    assert train.target_time.max()<test.timestamp.min()
    folds=list(expanding_cv(train,5))
    assert len(folds)==5
    for tr,va in folds:
        assert train.iloc[tr].target_time.max()<train.iloc[va].timestamp.min()

def test_monthly_walk_forward_dates():
    blocks=schedule()
    assert len(blocks)==130
    assert str(blocks[0][0].date())=="2016-01-01"
    assert str(blocks[-1][1].date())=="2026-12-01"
