"""Read-only Streamlit adapter for Adam's original tuned Part A exports."""
import hashlib

import pandas as pd
import streamlit as st

from dashboard import HORIZONS, MODELS_DIR, OUT
from src.model_export import load_model, predict_model

DEFAULT_MODEL = "CV-selected per horizon"
MODEL_OPTIONS = {
    "GaussianNB": "naive_bayes",
    "DecisionTree": "decision_tree",
    "RandomForest": "random_forest",
    "XGBoost": "xgboost",
    "SVM": "svm",
}
EXPORTS = MODELS_DIR / "part_a"


def run_paths():
    run_id = (EXPORTS / "latest.txt").read_text(encoding="utf-8").strip()
    if not run_id.isalnum():
        raise ValueError("Invalid export run ID.")
    return EXPORTS / run_id, OUT / "part_a" / run_id, OUT / "feature_importance" / run_id


@st.cache_resource(show_spinner=False)
def load_export(path, digest, modified_ns):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"File integrity check failed for {path.name}. Restore the original export.")
    return load_model(path)


def read_exports(selection):
    models, report, _ = run_paths()
    table = pd.read_csv(models / "model_manifest.csv").set_index(["horizon_days", "model"])
    winners = pd.read_csv(report / "selected_by_cv.csv").set_index("horizon_days")
    output = {}
    for horizon in HORIZONS:
        name = (winners.at[horizon, "model"] if selection == DEFAULT_MODEL
                else MODEL_OPTIONS[selection])
        record = table.loc[(horizon, name)]
        path = models / f"{horizon}d_{name}.joblib"
        artifact = load_export(path, record.sha256, path.stat().st_mtime_ns)
        meta = artifact["metadata"]
        if (meta["part_a_run_id"], meta["model_name"], meta["horizon_days"]) != (
            models.name, name, horizon
        ):
            raise ValueError(f"Unexpected model identity in {path.name}.")
        output[horizon] = artifact
    return output


def show_predictions(features, selection):
    models = read_exports(selection)
    _, report, _ = run_paths()
    st.subheader("Predict three horizons")
    if features is not None:
        selected = st.selectbox("Bar closing timestamp (UTC)", features.decision_time.iloc[::-1].tolist())
        row = features.loc[features.decision_time.eq(selected)]
        results = []
        for days, artifact in models.items():
            pred = predict_model(artifact, row).iloc[0]
            results.append({
                "Days": days,
                "Model": artifact["metadata"]["model_name"],
                "Direction": "Up" if pred.prediction else "Down / unchanged",
                "Score": float(pred.score),
                "Score type": "SVM margin" if pred.score_type == "decision_function" else "Probability of Up",
            })
        st.dataframe(pd.DataFrame(results), hide_index=True)
        st.caption("Predictions use the original Part A models. Historical selections can include training dates. SVM margins are not probabilities.")
    else:
        st.info("Upload OHLCV bars to predict at a timestamp.")
    st.caption("Metrics below describe the original held-out test data, independent of your upload.")
    for tab, (days, artifact) in zip(st.tabs([f"{h} days" for h in models]), models.items()):
        with tab:
            meta = artifact["metadata"]
            st.subheader(meta["model_name"].replace("_", " ").title())
            for col, (key, label) in zip(st.columns(3), [
                ("accuracy", "Accuracy"), ("f1", "F1"), ("roc_auc", "ROC AUC")
            ]):
                col.metric(label, f"{meta['test_metrics'][key]:.3f}")
            with st.expander("Parameters, cross-validation and test metrics"):
                st.json(meta["best_params"])
                st.dataframe(pd.DataFrame([meta["cv_scores"]]), hide_index=True)
                st.dataframe(pd.DataFrame([meta["test_metrics"]]), hide_index=True)
            with st.expander("Confusion matrices and ROC curves for all models"):
                for plot in ("confusion", "roc"):
                    st.image(str(report / "plots" / f"{plot}_{days}d.png"))
            if artifact["feature_importance"] is not None:
                table = pd.DataFrame(artifact["feature_importance"]).set_index("feature")
                with st.expander("Feature importance"):
                    st.bar_chart(table["importance_mean"], horizontal=True)
                    st.dataframe(table)
            else:
                st.caption("Feature importance is available for the CV-selected model only.")


def show_report():
    models, report, importance = run_paths()
    st.header("Part A results")
    st.caption(f"Original held-out evaluation · run {models.name}")
    winners = pd.read_csv(report / "selected_by_cv.csv")
    st.subheader("Selected by training cross-validation")
    st.dataframe(winners[["horizon_days", "model", "cv_mean_f1", "cv_std_f1", "cv_mean_accuracy"]], hide_index=True)
    st.subheader("Five classifiers and three baselines")
    st.dataframe(pd.read_csv(report / "test_metrics.csv"), hide_index=True)
    for row, tab in zip(winners.itertuples(), st.tabs([f"{h} days" for h in winners.horizon_days])):
        with tab:
            for plot in ("confusion", "roc"):
                st.image(str(report / "plots" / f"{plot}_{row.horizon_days}d.png"))
            st.image(str(importance / f"{row.horizon_days}d_{row.model}_importance.png"))
