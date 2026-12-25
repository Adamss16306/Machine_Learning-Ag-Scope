"""Regression checks for target labels and walk-forward sample counts."""

import pandas as pd
from streamlit.testing.v1 import AppTest

from dashboard import ROOT
from dashboard.part_b import METRICS, summarize


def dashboard():
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
    assert not app.error and not app.exception
    return app


def html(app):
    return " ".join(element.proto.body for element in app.get("html"))


def test_generic_uses_current_target_and_positive_class_only():
    app = dashboard()
    app.sidebar.radio[0].set_value("Research and tools").run()
    app.sidebar.radio[1].set_value("Time-series mode").run()
    assert "Class 1 = Up" in html(app)
    app.sidebar.radio[0].set_value("Research and tools").run()
    app.sidebar.radio[1].set_value("Generic tabular mode").run()
    assert not app.error and not app.exception
    assert "Class 1 = Up" not in html(app)
    assert "Class 1: virginica" in app.text[0].value
    app.sidebar.radio[2].set_value("Train").run()
    assert "Class 1 = Up" not in html(app)
    rows = pd.DataFrame({"x": range(100), "response": ["yes", "no"] * 50})
    app.file_uploader[0].upload("sample.csv", rows.to_csv(index=False).encode(), "text/csv").run()
    for positive, negative in (("yes", "no"), ("no", "yes")):
        next(x for x in app.selectbox if x.label == "Positive class").set_value(positive).run()
        assert not app.text
        app.button[0].click().run()
        assert not app.error and not app.exception
        assert f"Class 1: {positive}" in app.text[0].value
        assert f"Class 0: {negative}" in app.text[0].value
        app.button[-1].click().run()
        assert any(x.label == f"Probability of {positive}" for x in app.metric)
    app.sidebar.radio[0].set_value("Research and tools").run()
    app.sidebar.radio[1].set_value("Time-series mode").run()
    assert "Class 1 = Up" in html(app)


def test_published_counts_match_single_class_blocks():
    data = pd.read_csv(METRICS)
    for (days, _), block in data.groupby(["horizon_days", "model"]):
        means, counts = summarize(block)
        valid = {1: 130, 7: 129, 30: 98}[days]
        assert means.blocks.eq(130).all()
        assert counts[["roc_auc", "balanced_accuracy"]].eq(valid).all().all()
        assert counts[["accuracy", "f1", "precision", "recall"]].eq(130).all().all()
        for window, frame in block.groupby("window_type"):
            both = frame.n_up.between(1, frame.n_rows - 1)
            assert both.sum() == valid
            assert abs(means.at[window, "roc_auc"] - frame.loc[both, "roc_auc"].mean()) < 1e-12


def test_part_b_selection_updates_counts_and_excludes_missing_scores():
    app = dashboard()
    app.sidebar.radio[0].set_value("Research and tools").run()
    app.sidebar.radio[1].set_value("Part B results").run()
    app.selectbox[0].set_value(30)
    app.selectbox[2].set_value("roc_auc").run()
    assert not app.error and not app.exception
    assert html(app).count("98 of 130 blocks used") == 2
    assert app.dataframe[1].value.roc_auc.tolist() == [98, 98]
    app.selectbox[2].set_value("f1").run()
    assert html(app).count("130 of 130 blocks used") == 2
