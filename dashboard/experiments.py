import hashlib
import os
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from dashboard import CONFIG_PATH, FAST_MODE, HORIZONS, OUT, ROLL_MONTHS, ROOT, SEED
from dashboard.data_loader import read_features, save_table
from dashboard.data_splitter import course_split, expanding_cv, inner_holdout, plan
from dashboard.evaluation import baseline_predictions, bootstrap_comparisons, confusion_values, evaluate_predictions, prediction_frame, summarize, year_selection
from dashboard.feature_engineering import FEATURES, NUMERIC, CATEGORICAL
from dashboard.models import MODEL_NAMES, make_pipeline
from dashboard.target_engineering import horizon_frame
from dashboard.training import dump_joblib, fit_bundle, predict, train_course_model
from dashboard.tuning import tune, cv_score, printable_grid
from dashboard.visualization import plot_part_a
WINDOWS = ("expanding", "rolling")

def fingerprint(frame, *settings):
    digest = hashlib.sha256()
    digest.update(
        pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes()
    )
    digest.update(repr((tuple(frame.columns), SEED, settings)).encode())

    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())

    digest.update(CONFIG_PATH.read_bytes())
    digest.update((ROOT / "requirements.txt").read_bytes())
    return digest.hexdigest()[:16]

def run_dir(part, signature):
    return OUT / "dashboard" / part / signature

def record_run(part, folder):
    path = OUT / "dashboard" / part / "latest.txt"
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(folder.name, encoding="utf-8")
    tmp.replace(path)

def latest_run(part):
    return run_dir(part, (OUT / "dashboard" / part / "latest.txt").read_text(encoding="utf-8").strip())

def run_part_a():
    features = read_features()
    signature = fingerprint(features, "A", FAST_MODE)
    folder = run_dir("part_a", signature)
    evaluations, all_predictions, cv_grids, splits, winners, matrices = [], [], [], [], [], []
    for horizon in HORIZONS:
        train, test, removed = course_split(horizon_frame(features, horizon))
        cv = list(expanding_cv(train, 5))
        splits.append({
            "horizon": horizon, "partition": "outer_test",
            "train_start": train["timestamp"].min(), "train_end": train["timestamp"].max(),
            "max_train_target_time": train["target_time"].max(),
            "test_start": test["timestamp"].min(), "test_end": test["timestamp"].max(),
            "n_train": len(train), "n_test": len(test), "purged_rows": removed,
        })
        for fold, (tr, va) in enumerate(cv, 1):
            t, v = train.iloc[tr], train.iloc[va]
            splits.append({
                "horizon": horizon, "partition": f"cv_{fold}",
                "train_start": t["timestamp"].min(), "train_end": t["timestamp"].max(),
                "max_train_target_time": t["target_time"].max(),
                "test_start": v["timestamp"].min(), "test_end": v["timestamp"].max(),
                "n_train": len(t), "n_test": len(v), "purged_rows": int(va[0]) - len(t),
            })

        horizon_rows = []
        model_predictions = []
        for name in MODEL_NAMES:
            path = folder / "checkpoints" / f"{horizon}d_{name}.joblib"
            print(f"Part A {horizon}d {name}: {'resume' if path.exists() else 'train'}", flush=True)
            if path.exists():
                artifact = joblib.load(path)
            else:
                artifact = train_course_model(train, test, cv, name, horizon, FAST_MODE)
                dump_joblib(artifact, path)
            grid = artifact["grid"]
            pred = artifact["predictions"]
            model_predictions.append(pred)
            cv_grids.append(printable_grid(grid).assign(horizon=horizon, model=name))
            horizon_rows.append({
                "horizon": horizon, "model": name,
                **{f"cv_{key}": value for key, value in cv_score(grid).items()},
                **evaluate_predictions(pred),
            })
        comparison = pd.DataFrame(horizon_rows)
        winners.append(comparison.sort_values(
            ["cv_mean_test_balanced_accuracy", "cv_mean_test_accuracy"],
            ascending=False, kind="stable",
        ).iloc[0].to_dict())

        baseline = baseline_predictions(train, test, horizon=horizon)
        for name, group in baseline.groupby("model", sort=False):
            horizon_rows.append({"horizon": horizon, "model": name, **evaluate_predictions(group)})

        predictions = pd.concat([*model_predictions, baseline], ignore_index=True)
        for name, group in predictions.groupby("model", sort=False):
            matrices.append({
                "horizon": horizon, "model": name,
                **confusion_values(group["y"], group["prediction"]),
            })
        evaluations.extend(horizon_rows)
        all_predictions.append(predictions)
        plot_part_a(pd.DataFrame(horizon_rows), predictions, horizon, folder)

    save_table(pd.DataFrame(evaluations), folder / "comparison.csv", preview=100)
    save_table(pd.DataFrame(winners), folder / "best_by_cv.csv")
    save_table(pd.DataFrame(splits), folder / "splits.csv", preview=100)
    save_table(pd.DataFrame(matrices), folder / "confusion_matrices.csv", preview=100)
    grid = pd.concat(cv_grids, ignore_index=True)
    selected = grid.drop_duplicates(["horizon", "model"], keep="first")
    save_table(grid, folder / "grid_results.csv", preview=100)
    save_table(selected, folder / "best_params.csv", preview=100)
    save_table(pd.concat(all_predictions, ignore_index=True), folder / "test_predictions.csv")
    record_run("part_a", folder)

def run_part_b():
    if ROLL_MONTHS < 12:
        raise ValueError("ROLL_MONTHS must be at least 12.")
    data = read_features()
    folder = run_dir("part_b", fingerprint(data, "B", FAST_MODE, ROLL_MONTHS))
    all_folds, all_grids, all_predictions = [], [], []
    test_keys = {}
    for horizon in HORIZONS:
        frame = horizon_frame(data, horizon)
        for window in WINDOWS:
            for train, test, fold_row in plan(frame, horizon, window):
                fold = fold_row["fold"]
                actual_keys = test["timestamp"].tolist()
                key = (horizon, fold)
                if key in test_keys:
                    assert actual_keys == test_keys[key]
                else:
                    test_keys[key] = actual_keys
                all_folds.append(fold_row)
                metadata = {"horizon": horizon, "window": window, "fold": fold}
                baseline = baseline_predictions(train, test, **metadata)
                baseline["target_time"] = np.tile(test["target_time"].to_numpy(), 3)
                all_predictions.append(baseline)
                X, y = train[FEATURES], train["y"]
                cv = inner_holdout(train)
                print(f"Part B {horizon}d {window} fold {fold}/130", flush=True)
                for name in MODEL_NAMES:
                    checkpoint = folder / "checkpoints" / window / f"{horizon}d" / f"{fold:03d}_{name}.joblib"
                    if checkpoint.exists():
                        payload = joblib.load(checkpoint)
                    else:
                        pipeline = make_pipeline(name, NUMERIC, CATEGORICAL)
                        params, grid = tune(pipeline, name, X, y, cv, FAST_MODE)
                        bundle = fit_bundle(pipeline, params, name, X, y, cv[0])
                        labels, probabilities = predict(bundle, test[FEATURES])
                        pred = prediction_frame(test, labels, probabilities, model=name, **metadata)
                        pred["target_time"] = test["target_time"].to_numpy()
                        payload = {"predictions": pred, "grid": grid}
                        dump_joblib(payload, checkpoint)
                    all_predictions.append(payload["predictions"])
                    all_grids.append(printable_grid(payload["grid"]).assign(model=name, **metadata))

    fold_table = pd.DataFrame(all_folds)
    pred = pd.concat(all_predictions, ignore_index=True)
    pred["timestamp"] = pd.to_datetime(pred["timestamp"], utc=True)
    pred["target_time"] = pd.to_datetime(pred["target_time"], utc=True)
    pred["year"] = pred["timestamp"].dt.year
    assert not pred.duplicated(["horizon", "window", "model", "timestamp"]).any()

    save_table(fold_table, folder / "folds.csv")
    for window in WINDOWS:
        save_table(fold_table.loc[fold_table["window"].eq(window)], folder / f"folds_{window}.csv")
    save_table(fold_table.loc[fold_table["fold"].eq(130)], folder / "final_fold_sizes.csv")
    save_table(pd.concat(all_grids, ignore_index=True), folder / "inner_grid_results.csv")
    save_table(pred, folder / "predictions.csv")
    keys = ["horizon", "window", "model"]
    save_table(summarize(pred, keys), folder / "pooled_metrics.csv", preview=100)
    save_table(summarize(pred, [*keys, "year"]), folder / "yearly_metrics.csv", preview=24)
    choices, selected = year_selection(pred)
    save_table(choices, folder / "yearly_choices.csv", preview=100)
    if not selected.empty:
        save_table(selected, folder / "yearly_selected_predictions.csv")
        save_table(summarize(selected, ["horizon", "year"]),
                   folder / "yearly_selection_metrics.csv", preview=100)
        selected_pool = pd.DataFrame([
            {"horizon": h, **evaluate_predictions(group)}
            for h, group in selected.groupby("horizon")
        ])
        save_table(selected_pool, folder / "selection_pooled_metrics.csv")
    save_table(bootstrap_comparisons(pred), folder / "paired_block_bootstrap.csv", preview=100)
    record_run("part_b", folder)