import argparse
import hashlib
import io
import sys
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.model_selection import StratifiedKFold, train_test_split

from dashboard import CLEAN, DATA_PATH, FEATURE_DATA, HORIZONS, MODELS_DIR, SEED
from dashboard.data_loader import clean_bars, read_clean, run_data_quality, save_table
from dashboard.data_splitter import course_split, expanding_cv
from dashboard.evaluation import prediction_frame
from dashboard.feature_engineering import FEATURES, build_features
from dashboard.models import MODEL_NAMES, make_pipeline
from dashboard.target_engineering import add_targets, horizon_frame
from dashboard.training import evaluation_payload, fit_bundle, predict, train_course_model
from dashboard.tuning import tune
from dashboard.visualization import importance_plot

from dashboard.ui import MODEL_LABELS, choose_bar, day_label, heading, prediction_cards, setup, target_date
from dashboard.market import BAR, ONLINE, market_panel
from dashboard.part_a import (
    DEFAULT_MODEL, MODEL_OPTIONS, show_report, show_predictions,
)
from src.feature_engineering import build_features as build_part_a_features
from src.target_engineering import add_targets as add_part_a_targets

APP_JOBS = 1
APP_FAST_GRID = True


def csv_id(content):
    return hashlib.sha256(content).hexdigest()[:16]


@st.cache_data(show_spinner=False)
def prepare_silver(content):
    bars = clean_bars(io.BytesIO(content))
    return prepare_bars(bars)


def prepare_bars(bars):
    features = build_part_a_features(bars)
    labeled = add_part_a_targets(features, HORIZONS)
    # Sarah's interactive trainer uses timestamp as the decision and purge boundary.
    labeled["timestamp"] = labeled["decision_time"]
    return features, labeled


@st.cache_resource(show_spinner=False)
def load_saved(path, updated_at):
    return joblib.load(path)


def display_bundle(bundle):
    if bundle.get("source_run") == "app-smoke-fast-grid":
        st.info("Verified app-ready model • 5 chronological CV folds • one candidate per model (fast grid). Not the team’s final tuned Part A result.")
    st.write("Best parameters")
    st.json(bundle["params"])
    if "test_start" in bundle:
        st.caption(
            f"Evaluation test: {bundle['test_start']} through {bundle['test_end']}."
        )
    cv_labels = {
        "mean_test_accuracy": "Mean accuracy", "std_test_accuracy": "Accuracy SD",
        "mean_test_f1": "Mean F1", "std_test_f1": "F1 SD",
    }
    st.subheader("Cross-validation")
    st.dataframe(pd.DataFrame([bundle["cv"]]).rename(columns=cv_labels), hide_index=True)
    st.subheader("Test metrics")
    cols = st.columns(3)
    for col, key, title in zip(cols, ["accuracy", "f1", "roc_auc"], ["Accuracy", "F1", "ROC AUC"]):
        value = bundle["metrics"].get(key)
        col.metric(title, f"{value:.3f}" if value is not None and np.isfinite(value) else "N/A")
    st.dataframe(pd.DataFrame([bundle["metrics"]]), hide_index=True)

    left, right = st.columns(2)
    cm = bundle["confusion"]
    matrix = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    fig, ax = plt.subplots(figsize=(4, 3))
    ax.imshow(matrix, cmap="Blues")
    for i, j in np.ndindex(matrix.shape):
        ax.text(j, i, str(matrix[i, j]), ha="center", va="center",
                color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    ax.set(title="Confusion matrix", xlabel="Predicted class", ylabel="True class",
           xticks=[0, 1], yticks=[0, 1])
    left.pyplot(fig)
    plt.close(fig)

    roc = bundle["roc"]
    if roc is None:
        right.info("ROC AUC requires two classes in the test set.")
    else:
        fig, ax = plt.subplots(figsize=(4, 3))
        ax.plot(roc["fpr"], roc["tpr"], label=f"AUC = {bundle['metrics']['roc_auc']:.3f}")
        ax.plot([0, 1], [0, 1], "--", color="gray")
        ax.set(title="Test ROC", xlabel="False positive rate", ylabel="True positive rate")
        ax.legend()
        fig.tight_layout()
        right.pyplot(fig)
        plt.close(fig)

    with st.expander("Feature importance"):
        fig = importance_plot(bundle["importance"], bundle["model"])
        st.pyplot(fig)
        plt.close(fig)
        st.dataframe(bundle["importance"], hide_index=True)


def silver_training(labeled, model):
    trained = {}
    for horizon in HORIZONS:
        train, test, _ = course_split(horizon_frame(labeled, horizon))
        cv = list(expanding_cv(train, 5))
        artifact = train_course_model(
            train, test, cv, model, horizon, APP_FAST_GRID, n_jobs=APP_JOBS,
        )
        bundle = evaluation_payload(artifact, test[FEATURES], test["y"], APP_JOBS, importance_sample=256 if model == "SVM" else None)
        bundle.update({"test_start": test["timestamp"].min(), "test_end": test["timestamp"].max(), "source_run": "app-smoke-fast-grid"})
        trained[horizon] = bundle
    return trained


def show_silver(model, action):
    dataset_choices = ["Repository XAGUSD dataset", "Upload CSV"] if DATA_PATH.is_file() else ["Upload CSV"]
    if action == "Load saved":
        dataset_choices.append(ONLINE)
    dataset = st.selectbox("Dataset", dataset_choices, help="For an internet update choose Online XAG/USD, "
                           "then Update market data. Repository data is a fixed historical file."
                           if action == "Load saved" else "Use a long history for training.")
    if st.session_state.get("previous_dataset") != dataset:
        st.session_state.pop("silver_close", None)
        st.session_state.previous_dataset = dataset
    if dataset == ONLINE:
        snapshot = market_panel()
        if snapshot is None:
            return
        bars, features = snapshot
    elif dataset == "Upload CSV":
        st.caption("Use 4-hour bars from 2015 onward. Include timestamp (Unix milliseconds at open), "
                   "open, high, low, close and volume. Prediction needs 37 completed bars or more. "
                   "Training needs a longer history covering both classes.")
        upload = st.file_uploader("OHLCV CSV", type="csv", key="silver_upload")
        if upload is None:
            return
        content = upload.getvalue()
        if st.session_state.get("upload_id") != csv_id(content):
            st.session_state.pop("silver_close", None)
            st.session_state.upload_id = csv_id(content)
        # Keep the course date range fixed in its audit. Newer uploads are allowed for the app.
        cutoff = pd.Timestamp.now(tz="UTC") - BAR + pd.Timedelta(milliseconds=1)
        bars = clean_bars(io.BytesIO(content), end_exclusive=cutoff)
        features, labeled = prepare_bars(bars)
    else:
        content = DATA_PATH.read_bytes()
        bars = clean_bars(io.BytesIO(content))
        features, labeled = prepare_silver(content)

    with st.expander("Dataset preview & exploratory analysis"):
        a, b, c = st.columns(3)
        a.metric("Usable bars", f"{len(bars):,}")
        b.metric("First bar", str(bars.timestamp.min().date()))
        c.metric("Last bar", str(bars.timestamp.max().date()))
        st.line_chart(bars.set_index("timestamp")[["close"]])
        st.dataframe(bars.tail(10), hide_index=True)
        if dataset == "Repository XAGUSD dataset":
            from dashboard import OUT
            for figure in ("eda_class_balance.png", "eda_distribution_and_annual.png", "eda_autocorrelation.png", "eda_seasonality.png", "eda_regimes.png", "eda_correlation.png"):
                if (OUT / figure).exists():
                    st.image(str(OUT / figure), width="stretch")
    if action == "Train":
        key = ("silver", model, csv_id(content))
        if st.button("Train three horizons", type="primary"):
            with st.spinner("Training and evaluating three horizons…"):
                st.session_state["silver_result"] = (key, silver_training(labeled, model))
        saved = st.session_state.get("silver_result")
        if not saved or saved[0] != key:
            return
        bundles = saved[1]
    else:
        show_predictions(features, model)
        return

    st.subheader("Predict three horizons")
    if features is not None:
        selected = choose_bar(features)
        row = features.loc[features["decision_time"].eq(selected), FEATURES]
        st.caption("For historical timestamps, this is an illustrative prediction with the selected fitted model, not a historical out-of-sample backtest.")
        results = []
        for horizon, bundle in bundles.items():
            label, prob = predict(bundle, row)
            results.append({
                "horizon_days": horizon, "Target (UTC)": target_date(selected, horizon),
                "direction": "Up" if label[0] else "Down / unchanged",
                "probability_up": float(prob[0]),
            })
        prediction_cards(((r["horizon_days"], model, r["direction"], r["probability_up"], "probability")
                         for r in results), selected)
        with st.expander("Prediction table"):
            st.dataframe(pd.DataFrame(results), hide_index=True)
    else:
        st.info("Upload OHLCV bars to predict at a timestamp.")

    for tab, horizon in zip(st.tabs([day_label(h) for h in HORIZONS]), HORIZONS):
        with tab:
            display_bundle(bundles[horizon])


def normalize_generic(raw, target):
    X = raw.drop(columns=target).copy()
    if not len(X.columns):
        raise ValueError("Select a target with at least one other feature column.")
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = [column for column in X if column not in numeric]
    X[numeric] = X[numeric].replace([np.inf, -np.inf], np.nan)
    for column in categorical:
        X[column] = X[column].map(lambda value: str(value) if pd.notna(value) else np.nan)
    return X, numeric, categorical


def generic_training(raw, target, positive, name, feature_columns):
    raw = raw.loc[raw[target].notna(), [*feature_columns, target]].reset_index(drop=True)
    X, numeric, categorical = normalize_generic(raw, target)
    target_values = raw[target].astype(str)
    y = target_values.eq(positive).astype(int)
    negative = target_values.loc[y.eq(0)].iloc[0]
    Xtr, Xte, ytr, yte = train_test_split(
        X, y, test_size=.30, stratify=y, random_state=SEED
    )
    if ytr.value_counts().min() < 5 or yte.nunique() != 2:
        raise ValueError("Each class needs at least five training rows and a test example.")
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv = list(splitter.split(Xtr, ytr))
    pipeline = make_pipeline(name, numeric, categorical)
    params, grid = tune(pipeline, name, Xtr, ytr, cv, APP_FAST_GRID, APP_JOBS)
    bundle = fit_bundle(pipeline, params, name, Xtr, ytr, cv[-1], APP_JOBS)
    labels, prob = predict(bundle, Xte)
    predictions = prediction_frame(
        pd.DataFrame({"timestamp": yte.index, "y": yte.to_numpy()}), labels, prob
    )
    artifact = {"bundle": bundle, "predictions": predictions, "grid": grid}
    result = evaluation_payload(artifact, Xte, yte, APP_JOBS)
    result.update({
        "mode": "generic", "target": target, "positive": positive, "negative": negative,
        "numeric": numeric, "categorical": categorical,
        "numeric_defaults": {
            column: float(Xtr[column].median()) if Xtr[column].notna().any() else 0.0
            for column in numeric
        },
        "category_defaults": {
            column: str(Xtr[column].mode().iloc[0]) if Xtr[column].notna().any() else ""
            for column in categorical
        },
    })
    return result


def generic_predict_form(bundle, form_id):
    with st.form(f"generic_prediction_{form_id}"):
        st.subheader("Enter feature values")
        values = {}
        fields = st.columns(2)
        for index, column in enumerate(bundle["features"]):
            field = fields[index % 2]
            if column in bundle["numeric"]:
                values[column] = field.number_input(
                    column, value=bundle["numeric_defaults"][column],
                    key=f"numeric_{form_id}_{column}",
                )
            else:
                value = field.text_input(
                    column, value=bundle["category_defaults"][column],
                    key=f"category_{form_id}_{column}",
                )
                values[column] = value if value else np.nan
        submitted = st.form_submit_button("Predict", type="primary", icon=":material/arrow_forward:", icon_position="right")
    if submitted:
        labels, probabilities = predict(bundle, pd.DataFrame([values]))
        predicted = bundle["positive"] if labels[0] else bundle["negative"]
        st.text(f"Predicted {bundle['target']}: {predicted}")
        st.metric(f"Probability of {bundle['positive']}", f"{probabilities[0]:.1%}")


def show_generic(name, action):
    if action == "Load saved":
        options = sorted(MODELS_DIR.glob("generic_*.joblib"))
        if not options:
            st.info("No generic model is installed. Train one and export its joblib file.")
            return
        path = st.selectbox("Saved generic model", options, format_func=lambda p: MODEL_LABELS.get(p.stem.removeprefix("generic_"), p.stem))
        form_id = path.stem
        bundle = load_saved(str(path), path.stat().st_mtime_ns)
        if bundle.get("mode") != "generic":
            raise ValueError("The selected file is not a generic model bundle.")
    else:
        st.caption("Upload a CSV with at least one predictor and a target with exactly two classes. "
                   "Choose which class counts as positive before training.")
        upload = st.file_uploader("Generic classification CSV", type="csv", key="generic_upload")
        if upload is None:
            return
        content = upload.getvalue()
        raw = pd.read_csv(io.BytesIO(content))
        targets = [column for column in raw if raw[column].dropna().astype(str).nunique() == 2]
        if not targets:
            raise ValueError("The CSV needs a target column with exactly two observed classes.")
        left, right = st.columns(2)
        target = left.selectbox("Binary target", targets)
        positive = right.selectbox("Positive class", sorted(raw[target].dropna().astype(str).unique()),
                                   help="This value is encoded as 1. The other value is encoded as 0.")
        possible_features = [column for column in raw if column != target]
        selected = st.multiselect("Predictor columns", possible_features, default=possible_features)
        if not selected:
            st.info("Select at least one predictor.")
            return
        key = ("generic", csv_id(content), name, target, positive, tuple(selected))
        form_id = csv_id(repr(key).encode())
        if st.button("Train generic model", type="primary"):
            with st.spinner("Running stratified cross-validation…"):
                trained = generic_training(raw, target, positive, name, selected)
                st.session_state["generic_result"] = (key, trained)
        saved = st.session_state.get("generic_result")
        if not saved or saved[0] != key:
            return
        bundle = saved[1]
        export = io.BytesIO()
        joblib.dump(bundle, export, compress=3)

    if bundle.get("source_run") == "generic-iris-example":
        st.caption("Built-in example: scikit-learn Iris data, versicolor vs virginica. Train with your own CSV for other targets.")
    st.text(f"Target: {bundle['target']}\nClass 0: {bundle['negative']}    ·    Class 1: {bundle['positive']}")
    generic_predict_form(bundle, form_id)
    if action == "Train":
        st.download_button("Download trained model", export.getvalue(), f"generic_{name}.joblib",
                           icon=":material/download:")
    with st.expander("Model performance and feature importance"):
        display_bundle(bundle)


def run_app():
    st.set_page_config(page_title="Ag-Scope | Classification", page_icon="📈", layout="wide")
    mode = setup()

    from dashboard.final_ui import (
        show_final_models,
        show_further_evaluation,
        show_combined_tuning,
    )

    final_views = {
        "Final Deployment Models": show_final_models,
        "Further Evaluation": show_further_evaluation,
        "Combined Tuning Analysis": show_combined_tuning,
    }

    if mode in final_views:
        try:
            final_views[mode]()
        except (ValueError, KeyError, OSError) as exc:
            st.error(str(exc))
        finally:
            st.caption(
                "Academic research only. Not financial advice."
            )
        return
    generic = mode == "Generic tabular mode"
    try:
        if mode == "Part B results":
            from dashboard.part_b import show_walk_forward
            show_walk_forward()
            return
        if mode == "Part A results":
            show_report()
            return
        action = st.sidebar.radio("Model source", ["Load saved", "Train"], horizontal=True)
        name = None
        if not generic and action == "Load saved":
            name = st.sidebar.selectbox("Model", [DEFAULT_MODEL, *MODEL_OPTIONS],
                                        help="CV-selected uses the best training cross-validation F1 for each horizon.")
        elif action == "Train":
            name = st.sidebar.selectbox("Model", MODEL_NAMES, index=MODEL_NAMES.index("DecisionTree"))
            st.sidebar.html('<div class="ag-note">Training uses five validation folds and one parameter setting. '
                            'Your results stay in this session.</div>')
        if generic:
            heading("Classification  /  Tabular data", "Binary classification",
                    "Use the example model to predict a class, or choose Train to upload your own data."
                    if action == "Load saved" else "Choose a target, train a model and try a prediction.")
            show_generic(name, action)
        else:
            st.sidebar.html('<div class="ag-note">Class 1 = Up<br>Class 0 = Down or unchanged</div>')
            heading("Silver  /  XAGUSD  ·  4H", "Silver direction",
                    "Choose Online XAG/USD to update market data, or explore a historical close. Compare the direction after 1, 7 and 30 days."
                    if action == "Load saved" else "Train a model for all three horizons using chronological validation.")
            show_silver(name, action)
    except (ValueError, KeyError, OSError, pd.errors.ParserError) as exc:
        st.error(str(exc))
    finally:
        if not generic:
            st.caption("Academic study of historical silver prices. Predictions are estimates and do not constitute investment advice.")


def run_features():
    bars = read_clean()
    features = build_features(bars)
    if features.empty:
        raise ValueError("The data must contain more than 36 usable bars.")
    save_table(add_targets(features, bars), FEATURE_DATA)


def run_cli(argv):
    from dashboard.experiments import run_part_a, run_part_b
    from dashboard.training import export_models, export_demo_models
    from dashboard.visualization import run_eda, run_importance

    stages = {
        "quality": run_data_quality,
        "eda": run_eda,
        "features": run_features,
        "part-a": run_part_a,
        "part-b": run_part_b,
        "importance": run_importance,
        "export-models": export_models,
        "demo-models": export_demo_models,
    }

    parser = argparse.ArgumentParser(description="Sarah’s standalone dashboard and demo stages. Use main.py for official Part A experiments.")
    parser.add_argument("stage", choices=stages)
    args = parser.parse_args(argv)
    if args.stage == "eda" and not CLEAN.exists():
        run_data_quality()
    stages[args.stage]()


if __name__ == "__main__":
    from streamlit.runtime.scriptrunner import get_script_run_ctx
    if get_script_run_ctx(suppress_warning=True) is not None:
        run_app()
    else:
        run_cli(sys.argv[1:])
