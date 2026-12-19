import os
import joblib
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve
from dashboard import HORIZONS, MODELS_DIR, N_JOBS, SEED
from dashboard.data_loader import read_features, save_table
from dashboard.data_splitter import course_split
from dashboard.evaluation import confusion_values, evaluate_predictions, prediction_frame
from dashboard.feature_engineering import CATEGORICAL, FEATURES, NUMERIC
from dashboard.models import MODEL_NAMES, make_pipeline
from dashboard.target_engineering import horizon_frame
from dashboard.tuning import tune, cv_score

def fit_bundle(pipeline, params, name, X, y, calibration_split, workers=N_JOBS):
    pipe = clone(pipeline).set_params(**params)
    calibrator = None
    if name == "SVM":
        cal_train, cal_valid = calibration_split
        calibration_y = y.iloc[cal_valid]
        if calibration_y.nunique() < 2:
            raise ValueError("The training-only SVM calibration period needs both classes.")
        calibration_model = clone(pipe).fit(X.iloc[cal_train], y.iloc[cal_train])
        scores = calibration_model.decision_function(X.iloc[cal_valid]).reshape(-1, 1)
        calibrator = LogisticRegression(random_state=SEED).fit(scores, calibration_y)
    if name == "RandomForest":
        pipe.set_params(model__n_jobs=workers)
    pipe.fit(X, y)
    if name == "RandomForest":
        pipe.set_params(model__n_jobs=1)
    return {
        "pipeline": pipe, "calibrator": calibrator, "model": name,
        "params": params, "features": X.columns.tolist(),
    }

def predict(bundle, X):
    pipe = bundle["pipeline"]
    X = X.loc[:, bundle["features"]]
    labels = pipe.predict(X).astype(int)
    if bundle["calibrator"] is None:
        probabilities = pipe.predict_proba(X)[:, 1]
    else:
        scores = pipe.decision_function(X).reshape(-1, 1)
        probabilities = bundle["calibrator"].predict_proba(scores)[:, 1]
    return labels, probabilities

def dump_joblib(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    joblib.dump(obj, tmp, compress=3)
    tmp.replace(path)

def train_course_model(train, test, cv, name, horizon, fast, n_jobs=N_JOBS):
    pipeline = make_pipeline(name, NUMERIC, CATEGORICAL)
    X, y = train[FEATURES], train["y"]
    params, grid = tune(pipeline, name, X, y, cv, fast, n_jobs)
    bundle = fit_bundle(pipeline, params, name, X, y, cv[-1], n_jobs)
    p, prob = predict(bundle, test[FEATURES])
    predictions = prediction_frame(test, p, prob, model=name, horizon=horizon)
    return {"bundle": bundle, "grid": grid, "predictions": predictions}

def evaluation_payload(artifact, X_test, y_test, importance_jobs=None, importance_sample=None):
    from dashboard.visualization import feature_importance
    pred = artifact["predictions"]
    bundle = artifact["bundle"]
    roc = None
    if pred["y"].nunique() == 2:
        fpr, tpr, _ = roc_curve(pred["y"], pred["probability"], drop_intermediate=True)
        roc = {"fpr": fpr, "tpr": tpr}
    kwargs = {} if importance_jobs is None else {"n_jobs": importance_jobs}
    if importance_sample is not None and len(X_test) > importance_sample:
        sample = X_test.sample(n=importance_sample, random_state=SEED)
        importance = feature_importance(bundle, sample, y_test.loc[sample.index], **kwargs)
        importance["method"] = f"Test permutation F1 ({importance_sample}-row sample, 5 repeats)"
    else:
        importance = feature_importance(bundle, X_test, y_test, **kwargs)
    return {
        **bundle,
        "cv": cv_score(artifact["grid"]),
        "metrics": evaluate_predictions(pred),
        "confusion": confusion_values(pred["y"], pred["prediction"]),
        "roc": roc,
        "importance": importance,
    }

def export_models():
    from dashboard.experiments import latest_run
    run = latest_run("part_a")
    features = read_features()
    manifest = []
    for horizon in HORIZONS:
        train, test, _ = course_split(horizon_frame(features, horizon))
        warm_start = train["timestamp"].min()
        for model in MODEL_NAMES:
            filename = f"{horizon}d_{model}.joblib"
            target = MODELS_DIR / "dashboard_demo" / filename
            if target.exists():
                existing = joblib.load(target)
                if existing.get("source_run") == run.name:
                    manifest.append({"file": filename, "bytes": target.stat().st_size, "run": run.name})
                    continue
            print(f"Exporting {filename}", flush=True)
            artifact = joblib.load(run / "checkpoints" / filename)
            assert len(artifact["predictions"]) == len(test)
            assert artifact["predictions"]["timestamp"].tolist() == test["timestamp"].tolist()
            bundle = evaluation_payload(artifact, test[FEATURES], test["y"])
            bundle.update({
                "mode": "time-series", "horizon": horizon, "source_run": run.name,
                "train_start": warm_start, "train_end": train["timestamp"].max(),
                "test_start": test["timestamp"].min(), "test_end": test["timestamp"].max(),
            })
            dump_joblib(bundle, target)
            manifest.append({"file": filename, "bytes": target.stat().st_size, "run": run.name})
    files = pd.DataFrame(manifest)
    save_table(files, MODELS_DIR / "dashboard_demo" / "model_manifest.csv", preview=100)
    print(f"Total export size: {files['bytes'].sum() / (1024 ** 2):.2f} MiB", flush=True)

def export_demo_models():
    """Rebuild verified, fast-grid application bundles; not final tuned Part A."""
    from dashboard.data_splitter import expanding_cv
    features = read_features()
    rows = []
    for name in MODEL_NAMES:
        for horizon in HORIZONS:
            train, test, _ = course_split(horizon_frame(features, horizon))
            cv = list(expanding_cv(train, 5))
            print(f"Fast-grid demo: {name} / {horizon} days", flush=True)
            artifact = train_course_model(train, test, cv, name, horizon, True, n_jobs=1)
            bundle = evaluation_payload(artifact, test[FEATURES], test.y, 1,
                                        importance_sample=256 if name == "SVM" else None)
            bundle.update(mode="time-series", horizon=horizon, source_run="app-smoke-fast-grid",
                          train_start=train.timestamp.min(), train_end=train.timestamp.max(),
                          test_start=test.timestamp.min(), test_end=test.timestamp.max())
            path = MODELS_DIR / "dashboard_demo" / f"{horizon}d_{name}.joblib"
            # Prevent accidentally replacing official team exports.
            if path.exists() and joblib.load(path).get("source_run") != "app-smoke-fast-grid":
                raise ValueError(f"Refusing to overwrite final bundle {path.name}. Back it up first.")
            dump_joblib(bundle, path)
            rows.append({"file":path.name, "bytes":path.stat().st_size, "run":bundle["source_run"],
                         "cv_folds":5, "accuracy":bundle["metrics"]["accuracy"],"f1":bundle["metrics"]["f1"]})
            save_table(pd.DataFrame(rows), MODELS_DIR / "dashboard_demo" / "model_manifest.csv", preview=0)
