"""Presentation helpers shared by Ag-Scope's four dashboard views."""

from base64 import b64encode
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_LABELS = {
    "naive_bayes": "Gaussian NB", "decision_tree": "Decision tree",
    "random_forest": "Random forest", "xgboost": "XGBoost", "svm": "SVM",
    "GaussianNB": "Gaussian NB", "DecisionTree": "Decision tree",
    "RandomForest": "Random forest", "XGBoost": "XGBoost",
    "always_up": "Always up", "previous_period": "Previous period",
    "train_majority": "Training majority",
}
METRIC_LABELS = {
    "f1": "F1", "balanced_accuracy": "Balanced accuracy", "accuracy": "Accuracy",
    "precision": "Precision", "recall": "Recall", "roc_auc": "ROC AUC",
}


def day_label(days):
    return f"{days} day" if days == 1 else f"{days} days"


def setup():
    st.html(Path(__file__).with_name("style.css"))
    with st.sidebar:
        with st.container(key="brand"):
            st.title("Ag-Scope", anchor=False)
        page = st.radio(
            "Explore",
            ["Final Deployment Models", "Further Evaluation", "Research and tools"],
            key="workspace", width="stretch",
            format_func={
                "Final Deployment Models": "Silver forecast",
                "Further Evaluation": "How accurate is it?",
                "Research and tools": "Research & tools",
            }.get,
        )
        if page != "Research and tools":
            return page
        return st.radio(
            "Research & advanced tools",
            ["Combined Tuning Analysis", "Time-series mode", "Part A results",
             "Part B results", "Generic tabular mode"],
            key="research_workspace", width="stretch",
            format_func={
                "Combined Tuning Analysis": "Model tuning report",
                "Time-series mode": "Original silver analysis",
                "Part A results": "Part A — model comparison",
                "Part B results": "Part B — training windows",
                "Generic tabular mode": "Train on your own dataset",
            }.get,
        )


def heading(tag, title, description):
    st.html(f"""<div class="ag-head">
      <div class="ag-tag">{escape(tag)}</div>
      <h1>{escape(title)}</h1><p>{escape(description)}</p>
    </div>""")


def cards(rows):
    """Each card has a label, a value, a supporting line and a color category."""
    parts = []
    for label, value, note, color in rows:
        parts.append(f'<div class="ag-card ag-{color}"><div>{escape(str(label))}</div>'
                     f'<strong>{escape(str(value))}</strong><small>{escape(str(note))}</small></div>')
    st.html('<div class="ag-cards">' + "".join(parts) + '</div>')


def target_date(selected, days):
    """Nominal calendar horizon, not an assertion about future trading hours."""
    return (selected + pd.Timedelta(days=int(days))).strftime("%d %b %Y · %H:%M UTC")


def prediction_cards(results, selected):
    rows = []
    for days, name, direction, score, score_type in results:
        up = direction == "Up"
        score_text = (f"SVM margin {score:+.3f}" if score_type == "SVM margin"
                      else f"Up probability {score:.1%}")
        rows.append((f"{day_label(days)}  ·  {MODEL_LABELS.get(name, name)}",
                     ("↗ " if up else "↘ ") + direction,
                     f"{target_date(selected, days)}\n{score_text}", "up" if up else "down"))
    cards(rows)
    st.caption("Each direction compares with the selected close. Dates are calendar targets in UTC. "
               "If the market is closed, evaluation uses the first available close at or after the target.")


def choose_bar(features):
    """Only use completed bars through the chosen time in the price preview."""
    latest = features.decision_time.iloc[-1]
    now = pd.Timestamp.now(tz="UTC")
    age = int((now - latest).total_seconds() // 3600)
    if age >= 8:
        st.warning(f"Latest close in this dataset · {latest:%d %b %Y %H:%M UTC} "
                   f"({age // 24}d {age % 24}h ago). Dates start from the selected bar, not today. "
                   "The market may be closed or the data may be out of date.")
    else:
        st.caption(f"Latest completed close in this dataset · {latest:%d %b %Y %H:%M UTC}")
    left, right = st.columns([1, 1.25], vertical_alignment="center")
    with left:
        if "silver_close" in st.session_state and not features.decision_time.eq(st.session_state.silver_close).any():
            st.session_state.pop("silver_close", None)
        selected = st.selectbox("Bar closing timestamp (UTC)",
                                features.decision_time.iloc[::-1].tolist(),
                                format_func=lambda t: t.strftime("%d %b %Y  ·  %H:%M"),
                                icon=":material/schedule:", key="silver_close")
        if selected != latest:
            st.caption("Historical selection · choose the first timestamp to return to the latest bar.")
    history = features.loc[features.decision_time.le(selected), "close"].tail(60)
    if not history.empty:
        values = history.to_numpy(dtype=float)
        span = np.ptp(values)
        y = 41 - 36 * (values - values.min()) / span if span else np.full(len(values), 23)
        points = " ".join(f"{a:.2f},{b:.2f}" for a, b in zip(np.linspace(0, 210, len(y)), y))
        trend = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 210 48">
          <polygon points="0,48 {points} 210,48" fill="#D9F4ED"/>
          <polyline points="{points}" fill="none" stroke="#08786C" stroke-width="2"
            stroke-linejoin="round"/></svg>""" if len(values) > 1 else ""
        if trend:
            encoded = b64encode(trend.encode()).decode("ascii")
            trend = f'<img src="data:image/svg+xml;base64,{encoded}" alt="Recent closing prices">'
        right.html(f"""<div class="ag-price">
          <div><small>Close · USD</small><b>{values[-1]:,.3f}</b></div>
          <div>{trend}<small>{len(values)} closes through this bar</small></div></div>""")
    return selected


def metric_columns():
    return {k: st.column_config.NumberColumn(v, format="%.3f")
            for k, v in METRIC_LABELS.items()}
