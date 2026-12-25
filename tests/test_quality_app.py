import io
import pandas as pd
import numpy as np
from dashboard.data_loader import clean_bars
from dashboard import DATA_PATH, START, DATA_END
from dashboard.training import predict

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

def test_app_home_and_generic_mode():
    from streamlit.testing.v1 import AppTest
    from dashboard import ROOT
    at=AppTest.from_file(str(ROOT/"app.py"),default_timeout=60).run()
    assert not at.exception and not at.error
    assert at.title[0].value=="Ag-Scope"
    assert at.sidebar.radio[0].value == "Final Deployment Models"
    at.sidebar.radio[0].set_value("Research and tools").run()
    at.sidebar.radio[1].set_value("Time-series mode").run()
    assert any("Predict three horizons" in x.value for x in at.subheader)
    at.sidebar.selectbox[0].set_value("XGBoost").run()
    assert not at.exception and not at.error
    assert any("Predict three horizons" in x.value for x in at.subheader)
    at.sidebar.radio[0].set_value("Research and tools").run()
    at.sidebar.radio[1].set_value("Generic tabular mode").run()
    assert not at.exception and not at.error
    assert any("Built-in example" in c.value for c in at.caption)
    assert len(at.number_input) == 4
    at.button[0].click().run()
    assert not at.exception and not at.error
    assert any("Probability" in m.label for m in at.metric)
    at.sidebar.radio[2].set_value("Train").run()
    assert not at.exception and not at.error

def test_generic_binary_training_and_prediction():
    from app import generic_training
    rng=np.random.default_rng(42)
    n=160
    x=rng.normal(size=n)
    df=pd.DataFrame({"x":x,"color":np.where(x>0,"blue","gray"),"target":np.where(x>0,"yes","no")})
    b=generic_training(df,"target","yes","DecisionTree",["x","color"])
    labels,p=predict(b,pd.DataFrame({"x":[1.2],"color":["blue"]}))
    assert b["mode"]=="generic" and 0<=p[0]<=1 and labels[0] in [0,1]


def test_part_a_predictions_match_the_published_run():
    from app import prepare_silver
    from dashboard.part_a import DEFAULT_MODEL, read_exports, run_paths
    from src.model_export import predict_model
    features, labeled = prepare_silver(DATA_PATH.read_bytes())
    assert (features.decision_time - features.timestamp).eq(pd.Timedelta(hours=4)).all()
    assert labeled.timestamp.equals(features.decision_time)
    _, reports, _ = run_paths()
    original = pd.read_csv(reports / "test_predictions.csv", parse_dates=["decision_time"])
    models = read_exports(DEFAULT_MODEL)
    assert set(models) == {1, 7, 30}
    for days, artifact in models.items():
        meta = artifact["metadata"]
        assert meta["selected_by_cv"]
        selected = original.loc[original.horizon_days.eq(days) & original.model.eq(meta["model_name"])]
        sample = selected.iloc[::250]
        rows = features.set_index("decision_time").loc[sample.decision_time]
        actual = predict_model(artifact, rows)
        np.testing.assert_array_equal(actual.prediction, sample.y_pred)
        np.testing.assert_allclose(actual.score, sample.score, atol=1e-8)
        assert actual.score_type.eq(sample.score_type.iloc[0]).all()


def test_part_a_report():
    from streamlit.testing.v1 import AppTest
    from dashboard import ROOT
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Research and tools").run()
    at.sidebar.radio[1].set_value("Part A results").run()
    assert not at.exception and not at.error
    assert len(at.dataframe[0].value) == 3
    assert len(at.dataframe[1].value) == 24
