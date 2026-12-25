"""Public forecast and historical performance views; no training or tuning."""

import altair as alt
import pandas as pd
import streamlit as st

from dashboard import DATA_PATH
from dashboard.market import ONLINE, market_panel
from dashboard.final_models import load_final_models, predict_final_model
from dashboard.final_evaluation import (
    EVALUATION_DIR, read_approved_configurations, read_combined_tuning,
    read_further_evaluation,
)
from dashboard.plain_language import (
    METHOD_DETAILS, METRICS, method_label, horizon_label,
    historical_comparison, forecast_description,
)

SOURCE_LABELS = {
    "Repository dataset": "Saved silver prices (historical)",
    "Upload CSV": "Upload my own price history (CSV)",
    ONLINE: "Latest available silver prices (OANDA)",
}


def show_final_models():
    st.header("Silver price outlook")
    st.caption("Explore whether silver (XAG/USD) may rise or fall over the coming days. "
               "This is an experimental direction forecast, not a future price or trading signal.")

    try:
        manifest, artifacts = load_final_models()
    except FileNotFoundError as exc:
        st.info(str(exc))
        return
    except (TypeError, ImportError, AttributeError) as exc:
        st.error("The saved forecasts could not be loaded. Use the project's reference Python environment.")
        with st.expander("Error details"):
            st.write(str(exc))
        return

    cutoff = pd.to_datetime(manifest["training_cutoff"], utc=True)
    left, right = st.columns(2)
    horizon = left.selectbox("How far ahead?", [1, 7, 30], format_func=horizon_label)
    model = right.selectbox(
        "Forecast method", sorted({key[0] for key in artifacts}),
        format_func=method_label,
        help="Different methods learn different patterns. No method guarantees a correct forecast.",
    )
    st.caption(METHOD_DETAILS[model].split(": ", 1)[-1].capitalize())
    artifact = artifacts[(model, horizon)]
    metadata = artifact["metadata"]

    source = st.radio("Which prices should we use?",
                      list(SOURCE_LABELS), format_func=SOURCE_LABELS.get)
    if source == "Upload CSV":
        uploaded = st.file_uploader(
            "Upload silver prices (CSV)", type=["csv"], key="final_csv",
            help="Use 4-hour OHLCV price bars with enough history for the selected method.",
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
        st.caption("The online feed differs from the training data; historical results may not transfer.")
    else:
        bars = pd.read_csv(DATA_PATH)
        st.caption("The saved dataset is historical. Its last price is not today's live price.")

    if st.button("Generate forecast", key="final_forecast", type="primary"):
        with st.spinner("Reading prices and generating the forecast…"):
            data, predictions = predict_final_model(artifact, bars)

        latest = data.iloc[-1]
        decision = latest["decision_time"]
        target = decision + pd.Timedelta(days=horizon)
        age = pd.Timestamp.now(tz="UTC") - decision

        if age >= pd.Timedelta(hours=8):
            st.warning("These prices are historical or delayed. The result is not based on a current quote.")
        if decision < cutoff:
            st.warning("The price date is before the model's training cutoff. "
                       "This example is not an independent test of future accuracy.")

        direction, probability = forecast_description(predictions.iloc[-1])
        st.subheader("Your forecast")
        a, b, c = st.columns(3)
        a.metric("Expected direction", direction)
        b.metric("Starting price (USD)", f'{float(latest["close"]):,.2f}')
        c.metric("Forecast window", horizon_label(horizon))
        st.write(f"Based on the close at **{decision:%d %b %Y, %H:%M UTC}**; "
                 f"calendar target **{target:%d %b %Y, %H:%M UTC}**.")
        st.caption("The forecast compares the target price with the starting price. "
                   "It does not predict the amount of the change.")
        if probability is not None:
            st.metric("Model-estimated chance of a rise", probability)
            st.caption("This is the model's own probability estimate, not a verified chance of being right.")
        else:
            st.caption("This method predicts a direction but does not produce a probability estimate.")
        with st.expander("Raw prediction details"):
            st.dataframe(predictions.tail(1), width="stretch", hide_index=True)

    with st.expander("About this forecast method (technical details)"):
        st.write(METHOD_DETAILS[model])
        st.write("Training cutoff:", cutoff.isoformat())
        st.write("Feature set:", metadata["feature_set"])
        st.write("Training window:", metadata["window_type"])
        st.write("Training rows:", metadata["training_rows"])
        st.json(metadata["best_params"])
        st.write(artifact["features"])
        st.caption(f"{len(artifacts)} verified saved models. No retraining or tuning takes place here.")


def show_further_evaluation():
    st.header("How reliable were the forecasts?")
    st.caption("See how the methods performed on historical prices after tuning. "
               "These are walk-forward research results, not live results or the performance of today's saved model.")

    try:
        manifest, tables = read_further_evaluation()
    except FileNotFoundError as exc:
        st.info(str(exc))
        return

    start = pd.Timestamp(manifest["evaluation_start"])
    end = pd.Timestamp(manifest["evaluation_end"]) - pd.Timedelta(days=1)
    st.write(f"Historical evaluation: **{start:%d %b %Y} – {end:%d %b %Y}** (UTC).")
    horizon = st.selectbox("Forecast window", [1, 7, 30],
                           format_func=horizon_label, key="evaluation_horizon")
    pooled = historical_comparison(tables["pooled_summary"], tables["baseline_comparison"], horizon)
    best = pooled.iloc[0]
    st.subheader("At a glance")
    cols = st.columns(3)
    cols[0].metric("Highest fair success rate", f'{best["balanced_accuracy"]:.1%}')
    cols[1].metric("Matched simple rule", f'{best["baseline_ba"]:.1%}')
    cols[2].metric("Difference", f'{best["difference_pp"]:+.1f} pp')
    st.caption(f'Highest historical score: {best["method"]}. Compared with '
               f'{best["baseline_name"].lower()}, its strongest matching simple rule. '
               'pp means percentage points, not percent change.')
    if best["difference_pp"] <= 0:
        st.warning("Even the highest-scoring method did not beat its strongest matching simple rule.")
    elif best["balanced_accuracy"] <= .55:
        st.info("The highest fair success rate is close to the 50% no-skill reference. "
                "The results show limited directional evidence, not reliable future predictions.")
    st.caption("Fair success gives rises and falls or unchanged prices equal weight, even when one direction is more common.")

    st.subheader("Compare forecast methods")
    display = pd.DataFrame({
        "Forecast method": pooled["method"],
        "Right overall": pooled["accuracy"].map(lambda v: f"{v:.1%}"),
        "Fair success": pooled["balanced_accuracy"].map(lambda v: f"{v:.1%}"),
        "Strongest matched rule": pooled["baseline_name"],
        "Rule fair success": pooled["baseline_ba"].map(lambda v: f"{v:.1%}"),
        "Difference (pp)": pooled["difference_pp"].map(lambda v: f"{v:+.1f}"),
    })
    st.dataframe(display, width="stretch", hide_index=True)
    chart_data = pooled[["method", "balanced_accuracy", "baseline_ba"]].rename(
        columns={"balanced_accuracy": "Forecast method", "baseline_ba": "Simple rule"}
    ).melt(id_vars="method", var_name="series", value_name="score")
    chart = alt.Chart(chart_data).mark_bar().encode(
        x=alt.X("score:Q", title="Fair success rate", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("method:N", title=None, sort=pooled["method"].tolist()),
        yOffset="series:N",
        color=alt.Color("series:N", title=None),
        tooltip=["method:N", "series:N", alt.Tooltip("score:Q", format=".1%")],
    )
    st.altair_chart(chart, width="stretch")
    st.caption("The simple rule is selected from three published baselines for each matching configuration. "
               "This comparison does not change the previously approved models.")

    st.subheader("Performance over time")
    metric = st.selectbox("What would you like to compare?", list(METRICS),
                          format_func=lambda name: METRICS[name][0])
    label, explanation = METRICS[metric]
    st.caption(explanation)
    for table_name, period_options, title in [
        ("yearly_metrics", ["year", "test_year"], "By year"),
        ("monthly_metrics", ["test_start", "month", "test_month", "block_start"], "By month"),
    ]:
        table = tables[table_name]
        table = table.loc[table["horizon_days"].eq(horizon)].copy()
        period = next((p for p in period_options if p in table.columns), None)
        if period and metric in table.columns:
            table["method"] = table["model"].map(method_label)
            chart = alt.Chart(table).mark_line(point=True).encode(
                x=alt.X(f"{period}:O", title="Period"),
                y=alt.Y(f"{metric}:Q", title=label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                color=alt.Color("method:N", title="Method"),
                tooltip=[f"{period}:O", "method:N", alt.Tooltip(f"{metric}:Q", format=".1%")],
            )
            with st.expander(title, expanded=(table_name == "yearly_metrics")):
                st.altair_chart(chart, width="stretch")
                st.caption("Missing scores may occur when a period has insufficient examples of both directions.")

    with st.expander("Research details, original plots and data"):
        cols = st.columns(3)
        cols[0].metric("Configurations", manifest["configuration_count"])
        cols[1].metric("Historical training runs", manifest["completed_fits"])
        cols[2].metric("Historical predictions", manifest["prediction_count"])
        for prefix, title in [("confusion", "Confusion matrices"), ("roc", "ROC curves")]:
            path = EVALUATION_DIR / "plots" / f"{prefix}_{horizon}d.png"
            if path.exists():
                st.image(str(path), caption=title, width="stretch")
            else:
                st.info(f"Published plot unavailable: {path.name}")
        st.subheader("Approved model configurations")
        st.dataframe(read_approved_configurations(), width="stretch", hide_index=True)
        for name, table in tables.items():
            st.subheader(name.replace("_", " ").title())
            if "horizon_days" in table.columns:
                table = table.loc[table["horizon_days"].eq(horizon)]
            st.dataframe(table, width="stretch", hide_index=True)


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
