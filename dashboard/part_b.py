"""Read Osama's published walk-forward report without running training."""

import pandas as pd
import streamlit as st

from dashboard import ROOT

METRICS = ROOT / "results/summary/part_b/walk_forward_metrics.csv"


def show_walk_forward():
    st.subheader("Part B · Walk-forward results")
    st.caption("Published historical results. Each test block has equal weight in the means below.")
    if not METRICS.is_file():
        st.error("The Part B walk-forward metrics file is missing.")
        return
    data = pd.read_csv(METRICS, parse_dates=["test_start"])
    left, right = st.columns(2)
    horizon = left.selectbox("Horizon (days)", sorted(data.horizon_days.unique()))
    model = right.selectbox("Model or baseline", data.model.unique())
    selected = data.loc[(data.horizon_days == horizon) & (data.model == model)]
    metrics = ["f1", "balanced_accuracy", "accuracy", "precision", "recall", "roc_auc"]
    means = selected.groupby("window_type")[metrics].mean()
    means.insert(0, "blocks", selected.groupby("window_type").block_id.nunique())
    st.dataframe(means, width="stretch")
    metric = st.selectbox("Metric by test month", metrics)
    series = selected.pivot(index="test_start", columns="window_type", values=metric)
    if series.isna().all().all():
        st.info("This metric is unavailable for the selected model.")
    else:
        st.line_chart(series)
    with st.expander("Individual test blocks"):
        st.dataframe(selected, hide_index=True, width="stretch")
    st.download_button("Download selected blocks", selected.to_csv(index=False),
                       f"part_b_{model}_{horizon}d.csv", "text/csv")
