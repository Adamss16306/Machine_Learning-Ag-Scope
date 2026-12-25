"""Streamlit views for final deployment and published results."""

import pandas as pd
import streamlit as st

from dashboard import DATA_PATH
from dashboard.market import ONLINE, market_panel

from dashboard.final_models import (
    load_final_models,
    predict_final_model,
)

from dashboard.final_evaluation import (
    read_approved_configurations,
    read_combined_tuning,
    read_further_evaluation,
)


def show_final_models():
    st.header("Final Deployment Models")

    st.caption(
        "Approved configurations. Inference only. "
        "No training or hyperparameter tuning."
    )

    try:
        manifest, artifacts = load_final_models()
    except FileNotFoundError as exc:
        st.info(str(exc))
        st.dataframe(
            read_approved_configurations(),
            width="stretch",
            hide_index=True,
        )
        return

    st.success("15 verified final models loaded.")

    cutoff = pd.to_datetime(
        manifest["training_cutoff"], utc=True
    )

    st.write("Training cutoff:", cutoff.isoformat())

    model = st.selectbox(
        "Model",
        sorted({key[0] for key in artifacts}),
    )

    horizon = st.selectbox(
        "Prediction horizon (days)",
        [1, 7, 30],
    )

    artifact = artifacts[(model, horizon)]

    metadata = artifact["metadata"]

    st.write("Feature set:", metadata["feature_set"])
    st.write("Training window:", metadata["window_type"])
    st.write("Training rows:", metadata["training_rows"])

    with st.expander("Model configuration"):
        st.json(metadata["best_params"])
        st.write(artifact["features"])

    source = st.radio(
        "Data source",
        ["Repository dataset", "Upload CSV", ONLINE],
        horizontal=True,
    )

    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload H4 OHLCV data",
            type=["csv"],
            key="final_csv",
        )

        if uploaded is None:
            return

        bars = pd.read_csv(uploaded)
    elif source == ONLINE:
        snapshot = market_panel()

        if snapshot is None:
            return

        bars, _ = snapshot

        if bars is None or bars.empty:
            return

        st.caption(
            "Live feed differs from historical training data. "
            "Limited history may affect RSI values."
        )
    else:
        bars = pd.read_csv(DATA_PATH)

    if st.button("Generate forecast", key="final_forecast"):
        data, predictions = predict_final_model(
            artifact, bars
        )

        latest = data.iloc[-1]
        decision = latest["decision_time"]

        age = pd.Timestamp.now(tz="UTC") - decision

        if age >= pd.Timedelta(hours=8):
            st.warning(
                "Market data is stale. This forecast is based "
                "on a historical observation, not a current quote."
            )

        if decision < cutoff:
            st.warning(
                "The selected observation predates the "
                "training cutoff. This is not an "
                "out-of-sample forecast."
            )

        st.write("Decision time (UTC):", decision.isoformat())

        st.write(
            "Target time (UTC):",
            (decision + pd.Timedelta(days=horizon)).isoformat(),
        )

        st.write("Latest closing price:", latest["close"])

        st.subheader("Latest prediction")

        st.dataframe(
            predictions.tail(1),
            width="stretch",
            hide_index=True,
        )

        if model == "svm":
            st.caption(
                "SVM decision scores are margins, "
                "not probabilities."
            )

        with st.expander("Recent predictions"):
            st.dataframe(
                predictions.tail(30),
                width="stretch",
            )


def show_further_evaluation():
    st.header("Further Evaluation")

    st.caption(
        "Published walk-forward evaluation of fixed "
        "configurations, not deployment-model performance."
    )

    try:
        manifest, tables = read_further_evaluation()
    except FileNotFoundError as exc:
        st.info(str(exc))
        return

    cols = st.columns(3)

    cols[0].metric(
        "Configurations",
        manifest["configuration_count"],
    )

    cols[1].metric(
        "Completed fits",
        manifest["completed_fits"],
    )

    cols[2].metric(
        "Predictions",
        manifest["prediction_count"],
    )

    st.write(
        "Evaluation period:",
        manifest["evaluation_start"],
        "to",
        manifest["evaluation_end"],
        "(exclusive end)",
    )

    horizon = st.selectbox(
        "Horizon",
        [1, 7, 30],
        key="evaluation_horizon",
    )

    for name, table in tables.items():
        st.subheader(name.replace("_", " ").title())

        if "horizon_days" in table.columns:
            table = table.loc[
                table["horizon_days"].eq(horizon)
            ]

        st.dataframe(
            table,
            width="stretch",
            hide_index=True,
        )


def show_combined_tuning():
    st.header("Combined Tuning Analysis")

    st.caption(
        "Published tuning and validation results. "
        "Approved configurations are read-only."
    )

    tables = read_combined_tuning()

    st.metric(
        "Approved configurations",
        len(tables["selected_configurations"]),
    )

    name = st.selectbox(
        "Results table",
        list(tables),
        format_func=lambda value: (
            value.replace("_", " ").title()
        ),
    )

    table = tables[name]

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
    )

    st.download_button(
        "Download CSV",
        data=table.to_csv(index=False),
        file_name=f"{name}.csv",
        mime="text/csv",
    )
