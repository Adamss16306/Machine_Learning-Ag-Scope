"""Explore the team's published walk-forward results without retraining."""

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import ROOT
from dashboard.ui import METRIC_LABELS, MODEL_LABELS, cards, heading, metric_columns

METRICS = ROOT / "results/summary/part_b/walk_forward_metrics.csv"


def summarize(selected):
    """Give each defined score equal weight and retain its actual denominator."""
    group = selected.groupby("window_type")
    scores = group[list(METRIC_LABELS)]
    means = scores.mean()
    means.insert(0, "blocks", group.block_id.nunique())
    return means, scores.count()


def show_walk_forward():
    heading("Part B  /  Walk-forward evaluation", "Compare training windows",
            "Expanding uses all earlier data. Rolling uses the most recent 12 months.")
    if not METRICS.is_file():
        st.error("The Part B walk-forward metrics file is missing.")
        return
    data = pd.read_csv(METRICS, parse_dates=["test_start"])
    left, middle, right = st.columns([1, 1.6, 1.4])
    horizon = left.selectbox("Horizon (days)", sorted(data.horizon_days.unique()))
    model = middle.selectbox("Model or baseline", data.model.unique(),
                             format_func=lambda m: MODEL_LABELS.get(m, m))
    metric = right.selectbox("Metric", list(METRIC_LABELS), format_func=METRIC_LABELS.get)
    selected = data.loc[(data.horizon_days == horizon) & (data.model == model)]
    means, counts = summarize(selected)
    rows = []
    for window, record in means.iterrows():
        score = record[metric]
        label = f"{window.title()} · {METRIC_LABELS[metric]}"
        count = f"{counts.at[window, metric]} of {int(record.blocks)} blocks used"
        rows.append((label, f"{score:.3f}" if pd.notna(score) else "N/A", count,
                     "up" if window == "expanding" else "violet"))
    cards(rows)
    st.caption("Each valid block has equal weight. Blocks with one observed class have no "
               "ROC AUC or balanced accuracy. These scores are excluded from their means.")
    st.subheader("Performance by test block")
    if selected[metric].isna().all():
        st.info("This metric is unavailable for the selected model.")
    else:
        # Keep gaps visible where a metric is undefined.
        chart = alt.Chart(selected).mark_line(point=True, invalid="break-paths-show-domains").encode(
            x=alt.X("test_start:T", title=None, scale=alt.Scale(type="utc"),
                    axis=alt.Axis(format="%Y", tickCount=6)),
            y=alt.Y(f"{metric}:Q", title=METRIC_LABELS[metric], scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("window_type:N", title=None, legend=alt.Legend(orient="top"),
                            scale=alt.Scale(domain=["expanding", "rolling"], range=["#08786C", "#6054BA"])),
            tooltip=[alt.Tooltip("test_start:T", title="Block start", format="%b %Y"),
                     alt.Tooltip("window_type:N", title="Window"),
                     alt.Tooltip(f"{metric}:Q", title=METRIC_LABELS[metric], format=".3f")])
        st.altair_chart(chart.properties(height=250), width="stretch")
    st.subheader("All metrics")
    st.dataframe(means, column_config={"window_type": "Window", "blocks": "Total blocks",
                                       **metric_columns()}, width="stretch")
    st.caption("Valid blocks in each average")
    st.dataframe(counts, column_config={"window_type": "Window", **METRIC_LABELS}, width="stretch")
    with st.expander("Individual test blocks"):
        st.dataframe(selected, hide_index=True, width="stretch")
    st.download_button("Download selected blocks", selected.to_csv(index=False),
                       f"part_b_{model}_{horizon}d.csv", "text/csv", icon=":material/download:")
