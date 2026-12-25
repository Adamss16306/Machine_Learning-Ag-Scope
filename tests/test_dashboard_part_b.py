import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard import ROOT
from dashboard.part_b import METRICS


def test_published_walk_forward_results():
    data = pd.read_csv(METRICS)
    assert set(data.horizon_days) == {1, 7, 30}
    assert set(data.window_type) == {"rolling", "expanding"}
    assert data.model.nunique() == 8
    assert not data.duplicated(["model", "horizon_days", "window_type", "block_id"]).any()
    blocks = data.groupby(["model", "horizon_days", "window_type"]).block_id.nunique()
    assert len(blocks) == 48 and blocks.eq(130).all()
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.sidebar.radio[0].set_value("Research and tools").run()
    at.sidebar.radio[1].set_value("Part B results").run()
    assert not at.exception and not at.error
    at.selectbox[0].set_value(30)
    at.selectbox[1].set_value("decision_tree").run()
    assert not at.exception and not at.error
    expected = data.query("horizon_days == 30 and model == 'decision_tree'")
    pd.testing.assert_series_equal(at.dataframe[0].value.f1,
                                   expected.groupby("window_type").f1.mean())
