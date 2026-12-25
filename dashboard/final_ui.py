"""User-facing silver forecasts and historical accuracy, with research kept separate."""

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
    historical_comparison, forecast_description, automatic_method, overall_accuracy,
)

SOURCE_LABELS = {
    "Repository dataset": "Saved prices (historical)",
    ONLINE: "Online prices",
    "Upload CSV": "Upload a price file",
}
HORIZON_LABELS = {1: "Tomorrow (1 day)", 7: "Next week (7 days)", 30: "In a month (30 days)"}


def show_final_models():
    st.header("Will silver go up or down?")
    st.caption("Choose a time period and get a research-based silver price direction forecast.")

    try:
        manifest, artifacts = load_final_models()
        selected = read_approved_configurations()
    except FileNotFoundError:
        st.info("Forecasts are not available yet.")
        return
    except (TypeError, ImportError, AttributeError) as exc:
        st.error("Forecasts could not be loaded in this environment.")
        with st.expander("Error details"):
            st.write(str(exc))
        return

    cutoff = pd.to_datetime(manifest["training_cutoff"], utc=True)
    with st.container(border=True):
        horizon = st.radio("When?", [1, 7, 30], horizontal=True,
                           format_func=HORIZON_LABELS.get)
        source = st.radio("Use prices from", list(SOURCE_LABELS),
                          format_func=SOURCE_LABELS.get, horizontal=True)
        with st.expander("Advanced settings"):
            choice = st.selectbox(
                "Forecast method", ["auto", *sorted({key[0] for key in artifacts})],
                format_func=lambda name: "Automatic" if name == "auto" else method_label(name),
            )
            st.caption("Automatic uses the highest earlier validation score for this period. "
                       "It does not select methods using the later evaluation results.")
        model = automatic_method(selected, horizon) if choice == "auto" else choice
        artifact = artifacts[(model, horizon)]
        metadata = artifact["metadata"]
        if source == "Upload CSV":
            uploaded = st.file_uploader(
                "Choose a CSV file", type=["csv"], key="final_csv",
                help="The file must contain 4-hour silver OHLCV price bars and enough history.",
            )
            if uploaded is None:
                return
            bars = pd.read_csv(uploaded)
        elif source == ONLINE:
            snapshot = market_panel(simple=True)
            if snapshot is None:
                return
            bars, _ = snapshot
            if bars is None or bars.empty:
                return
        else:
            bars = pd.read_csv(DATA_PATH)
            st.caption("Saved prices are historical, not a live quote.")

        generate = st.button("Generate forecast", key="final_forecast", type="primary", width="stretch")

    if generate:
        with st.spinner("Generating your forecast…"):
            data, predictions = predict_final_model(artifact, bars)
        latest = data.iloc[-1]
        decision = latest["decision_time"]
        target = decision + pd.Timedelta(days=horizon)
        is_historical = pd.Timestamp.now(tz="UTC") - decision >= pd.Timedelta(hours=8)
        if is_historical:
            st.warning("Historical or delayed prices. This is not a current market forecast.")
        if decision < cutoff:
            st.caption("This price predates the training cutoff; the forecast is an example, not an independent test.")

        direction, probability = forecast_description(predictions.iloc[-1])
        with st.container(border=True):
            st.subheader("Your forecast")
            st.metric("Expected direction", direction)
            a, b = st.columns(2)
            a.metric("Starting price (USD)", f'{float(latest["close"]):,.2f}')
            b.metric("Target date", f"{target:%d %b %Y}")
            st.caption(f"Starting price date: {decision:%d %b %Y, %H:%M UTC}. "
                       "The result predicts direction only, not the future dollar price.")
            try:
                _, tables = read_further_evaluation()
                evaluated = tables["pooled_summary"]
                row = evaluated.loc[evaluated["model"].eq(model) & evaluated["horizon_days"].eq(horizon)].iloc[0]
                st.metric("Historical accuracy", f'{row["accuracy"]:.1%}')
                st.caption("How often this method predicted the correct direction in past testing. "
                           "This is not a guarantee about the forecast above.")
                if row["balanced_accuracy"] <= .50:
                    st.warning("Historical results did not exceed the 50% fair-success reference.")
            except FileNotFoundError:
                st.info("Historical accuracy is not available.")
        with st.expander("Recent silver prices"):
            recent = data[["decision_time", "close"]].tail(60).set_index("decision_time")
            st.line_chart(recent.rename(columns={"close": "Silver price (USD)"}), color="#168777")
            st.caption("Past prices only. This is not a projected price chart.")
        with st.expander("How was this prediction made?"):
            st.write(METHOD_DETAILS[model])
            if probability is not None:
                st.write("Model-estimated probability of a rise:", probability)
                st.caption("A model estimate, not measured forecast accuracy or calibrated certainty.")
            else:
                st.caption("This method returns a direction rather than a probability.")
            st.dataframe(predictions.tail(1), width="stretch", hide_index=True)

    with st.expander("Technical model information"):
        st.write(METHOD_DETAILS[model])
        st.write("Training cutoff:", cutoff.isoformat())
        st.write("Feature set:", metadata["feature_set"])
        st.write("Training window:", metadata["window_type"])
        st.write("Training rows:", metadata["training_rows"])
        st.json(metadata["best_params"])
        st.write(artifact["features"])
        st.caption(f"{len(artifacts)} verified saved models. No training or tuning takes place here.")


def show_further_evaluation():
    st.header("How accurate are the forecasts?")
    try:
        manifest, tables = read_further_evaluation()
        selected = read_approved_configurations()
    except FileNotFoundError:
        st.info("Historical accuracy is not available yet.")
        return

    start = pd.Timestamp(manifest["evaluation_start"])
    end = pd.Timestamp(manifest["evaluation_end"]) - pd.Timedelta(days=1)
    st.caption(f"Historical testing from {start:%d %b %Y} to {end:%d %b %Y}. "
               "Results are from past walk-forward tests, not live performance.")
    overall = overall_accuracy(tables["pooled_summary"])
    st.metric("Overall historical accuracy", f"{overall:.1%}")
    st.caption(f"About {overall * 100:.0f} out of 100 predictions were right across all 15 model-and-period combinations.")
    horizon = st.selectbox("Which forecast period?", [1, 7, 30],
                           format_func=HORIZON_LABELS.get, key="evaluation_horizon")
    pooled = historical_comparison(tables["pooled_summary"], tables["baseline_comparison"], horizon)
    default = pooled.loc[pooled["model"].eq(automatic_method(selected, horizon))].iloc[0]
    best = pooled.sort_values("accuracy", ascending=False, kind="stable").iloc[0]
    baseline = tables["baseline_comparison"]
    always = baseline.loc[baseline["candidate_id"].eq(default["candidate_id"]) &
                          baseline["baseline"].eq("always_up")].iloc[0]
    with st.container(border=True):
        c1, c2, c3 = st.columns(3)
        c1.metric("Automatic forecast", f'{default["accuracy"]:.1%}')
        c2.metric("Best historical result", f'{best["accuracy"]:.1%}')
        c3.metric("Always predicting up", f'{always["baseline_accuracy"]:.1%}')
        st.caption("These are the percentages of correct predictions. "
                   "The best historical result is a comparison, not the automatic method used in forecasts.")
        if best["accuracy"] <= always["baseline_accuracy"]:
            st.warning("Even the best historical method did not beat simply predicting a rise on overall accuracy.")
        else:
            st.info("Past accuracy is limited and may change as the market changes.")

    st.subheader("Compare forecasts")
    chart = alt.Chart(pooled).mark_bar(cornerRadiusEnd=4).encode(
        x=alt.X("accuracy:Q", title="Correct predictions", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("method:N", title=None, sort="-x"),
        color=alt.value("#168777"),
        tooltip=[alt.Tooltip("method:N", title="Forecast method"), alt.Tooltip("accuracy:Q", title="Accuracy", format=".1%")],
    )
    rule = alt.Chart(pd.DataFrame({"accuracy": [always["baseline_accuracy"]]})).mark_rule(
        color="#73828c", strokeDash=[5, 5], size=2
    ).encode(x="accuracy:Q")
    st.altair_chart(chart + rule, width="stretch")
    st.caption("Dashed line: how often simply predicting a rise was correct.")

    with st.expander("Why accuracy alone can be misleading"):
        st.write("If silver rises often, always guessing 'up' can look good. "
                 "Fair success gives rises and falls/unchanged prices equal importance.")
        fair = pooled.iloc[0]
        st.metric("Highest fair success rate", f'{fair["balanced_accuracy"]:.1%}')
        st.caption(f'Best fair result: {fair["method"]}; its strongest matched simple rule scored '
                   f'{fair["baseline_ba"]:.1%}. A fair score of 50% is the no-skill reference.')
        if fair["difference_pp"] <= 0:
            st.warning("Even the highest fair score did not beat its strongest matched simple rule.")
        display = pd.DataFrame({
            "Method": pooled["method"],
            "Right overall": pooled["accuracy"].map(lambda v: f"{v:.1%}"),
            "Fair success": pooled["balanced_accuracy"].map(lambda v: f"{v:.1%}"),
            "Simple rule": pooled["baseline_name"],
            "Rule fair success": pooled["baseline_ba"].map(lambda v: f"{v:.1%}"),
            "Difference (percentage points)": pooled["difference_pp"].map(lambda v: f"{v:+.1f}"),
        })
        st.dataframe(display, width="stretch", hide_index=True)

    with st.expander("Detailed research results"):
        cols = st.columns(3)
        cols[0].metric("Configurations", manifest["configuration_count"])
        cols[1].metric("Historical training runs", manifest["completed_fits"])
        cols[2].metric("Historical predictions", manifest["prediction_count"])
        metric = st.selectbox("Performance measure", list(METRICS),
                              format_func=lambda name: METRICS[name][0])
        label, explanation = METRICS[metric]
        st.caption(explanation)
        for table_name, periods, title in [
            ("yearly_metrics", ["year", "test_year"], "By year"),
            ("monthly_metrics", ["test_start", "month", "test_month", "block_start"], "By month"),
        ]:
            table = tables[table_name]
            table = table.loc[table["horizon_days"].eq(horizon)].copy()
            period = next((p for p in periods if p in table.columns), None)
            if period and metric in table.columns:
                table["method"] = table["model"].map(method_label)
                st.subheader(title)
                trend = alt.Chart(table).mark_line(point=True).encode(
                    x=alt.X(f"{period}:O", title="Period"),
                    y=alt.Y(f"{metric}:Q", title=label, scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                    color=alt.Color("method:N", title="Method"),
                    tooltip=[f"{period}:O", "method:N", alt.Tooltip(f"{metric}:Q", format=".1%")],
                )
                st.altair_chart(trend, width="stretch")
        for prefix, title in [("confusion", "Confusion matrices"), ("roc", "ROC curves")]:
            path = EVALUATION_DIR / "plots" / f"{prefix}_{horizon}d.png"
            if path.exists():
                st.image(str(path), caption=title, width="stretch")
            else:
                st.info(f"Published plot unavailable: {path.name}")
        st.subheader("Approved model configurations")
        st.dataframe(selected, width="stretch", hide_index=True)
        for name, table in tables.items():
            st.subheader(name.replace("_", " ").title())
            if "horizon_days" in table.columns:
                table = table.loc[table["horizon_days"].eq(horizon)]
            st.dataframe(table, width="stretch", hide_index=True)


def show_combined_tuning():
    st.header("How the forecast methods were tested")
    st.caption("The research team compared five learning methods across three forecast periods "
               "using historical validation before the final evaluation.")
    tables = read_combined_tuning()
    st.metric("Approved forecast configurations", len(tables["selected_configurations"]))
    st.write("The saved models use these approved settings. Nothing is changed or retrained on this page.")
    with st.expander("Technical tuning tables"):
        name = st.selectbox("Results table", list(tables),
                            format_func=lambda value: value.replace("_", " ").title())
        table = tables[name]
        st.dataframe(table, width="stretch", hide_index=True)
        st.download_button("Download CSV", data=table.to_csv(index=False),
                           file_name=f"{name}.csv", mime="text/csv")
