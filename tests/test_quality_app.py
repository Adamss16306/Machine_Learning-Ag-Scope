import io
import pandas as pd
import numpy as np
from src.data_loader import clean_bars
from src import DATA_PATH, START, DATA_END, MODELS_DIR
from src.training import predict
from src.feature_engineering import build_features
from src import HORIZONS
import joblib

def test_repository_data():
    bars, checks, missing, gaps, flags=clean_bars(DATA_PATH,diagnostics=True)
    assert len(bars)==19064
    assert bars.timestamp.min()>=START and bars.timestamp.max()<DATA_END
    assert bars.timestamp.is_monotonic_increasing and bars.timestamp.is_unique
    assert bars.isna().sum().sum()==0
    assert len(gaps)==630 and len(flags)==113

def test_bad_bars_date_bounds_and_dedup():
    t=pd.Timestamp("2020-01-01",tz="UTC").value//10**6
    invalid=pd.Timestamp("2027-01-01",tz="UTC").value//10**6
    raw=pd.DataFrame([
        [t,10,12,9,11,1],[t,10,12,9,11,1],
        [t+14400000,10,9,11,10,1],
        [t+28800000,10,12,9,11,-1],
        [invalid,10,12,9,11,1],
    ],columns=["timestamp","open","high","low","close","volume"])
    clean=clean_bars(io.StringIO(raw.to_csv(index=False)))
    assert len(clean)==2 and pd.isna(clean.volume.iloc[-1])

def test_delivered_time_series_bundles():
    row=build_features(clean_bars(DATA_PATH)).tail(1)
    from src.models import MODEL_NAMES
    for name in MODEL_NAMES:
        for h in HORIZONS:
            b=joblib.load(MODELS_DIR/f"{h}d_{name}.joblib")
            labels, probabilities=predict(b,row)
            assert labels[0] in [0,1] and 0<=probabilities[0]<=1
            assert b["cv"] and b["metrics"] and b["horizon"]==h
            assert b["model"]==name
            assert b["test_start"]>b["train_end"]

def test_app_home_and_generic_mode():
    from streamlit.testing.v1 import AppTest
    from src import ROOT
    at=AppTest.from_file(str(ROOT/"main.py"),default_timeout=60).run()
    assert not at.exception
    assert at.title[0].value=="Ag-Scope"
    assert any("Predict three horizons" in x.value for x in at.subheader)
    at.sidebar.selectbox[0].set_value("XGBoost").run()
    assert not at.exception
    assert any("Predict three horizons" in x.value for x in at.subheader)
    at.sidebar.radio[0].set_value("Generic tabular mode").run()
    assert not at.exception
    assert any("Built-in example" in c.value for c in at.caption)
    assert len(at.number_input) == 4
    at.button[0].click().run()
    assert not at.exception
    assert any("Probability" in m.label for m in at.metric)
    at.sidebar.radio[1].set_value("Train").run()
    assert not at.exception

def test_generic_binary_training_and_prediction():
    from main import generic_training
    rng=np.random.default_rng(42)
    n=160
    x=rng.normal(size=n)
    df=pd.DataFrame({"x":x,"color":np.where(x>0,"blue","gray"),"target":np.where(x>0,"yes","no")})
    b=generic_training(df,"target","yes","DecisionTree",["x","color"])
    labels,p=predict(b,pd.DataFrame({"x":[1.2],"color":["blue"]}))
    assert b["mode"]=="generic" and 0<=p[0]<=1 and labels[0] in [0,1]
