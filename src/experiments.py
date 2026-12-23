"""Run Part A: train all pipelines, freeze CV choices, then evaluate."""

import hashlib
import json
import platform

from importlib.metadata import version
from pathlib import Path

import joblib
import pandas as pd

from src.data_splitter import (
    horizon_frame,
    chronological_split,
    expanding_cv,
)
from src.evaluation import (
    model_predictions,
    baseline_predictions,
    evaluate_predictions,
)
from src.models import MODEL_NAMES
from src.training import train_and_checkpoint, _atomic_dump
from src.visualization import save_evaluation_plots


def _read_features(path, horizons):
    dtype = {
        "hour": str,
        "day_of_week": str,
    }

    dtype.update({
        f"label_{h}": "Int64"
        for h in horizons
    })

    data = pd.read_csv(path, dtype=dtype)

    date_columns = [
        "timestamp",
        "decision_time",
    ] + [
        f"target_time_{h}"
        for h in horizons
    ]

    for column in date_columns:
        data[column] = pd.to_datetime(
            data[column], utc=True
        )

    return data


def _evaluation_signature(data, bundles):
    """Identify the dataset, fitted pipelines, and evaluation code."""

    digest = hashlib.sha256()

    digest.update(
        repr((
            tuple(data.columns),
            tuple(data.dtypes.astype(str)),
        )).encode()
    )

    digest.update(
        pd.util.hash_pandas_object(
            data, index=False
        ).to_numpy().tobytes()
    )

    for bundle in bundles.values():
        digest.update(
            bundle["signature"].encode()
        )

    source = Path(__file__).parent

    digest.update(
        (source / "evaluation.py").read_bytes()
    )
    digest.update(
        Path(__file__).read_bytes()
    )

    return digest.hexdigest()


def _write_csv(frame, path):
    frame.to_csv(path, index=False)


def run_part_a(config, features_path, output_dir):
    """Train all models before generating final-test predictions."""

    names = tuple(config["models"])
    horizons = tuple(config["targets"]["horizons"])
    settings = config["part_a"]

    if (
        len(names) != 5
        or set(names) != set(MODEL_NAMES)
    ):
        raise ValueError(
            "Part A requires all five configured model names exactly once."
        )

    if (
        len(horizons) != 3
        or set(horizons) != {1, 7, 30}
    ):
        raise ValueError(
            "Part A requires horizons 1, 7, and 30 exactly once."
        )

    if (
        settings["train_fraction"] != 0.70
        or settings["cv_folds"] != 5
    ):
        raise ValueError(
            "Part A requires a chronological 70/30 split and five CV folds."
        )

    seed = config["project"]["random_state"]

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    data = _read_features(features_path, horizons)

    frames = {}
    bundles = {}

    split_rows = []
    fold_rows = []
    cv_rows = []
    grids = []

    # Phase 1: finish every model/horizon using training data only.
    for horizon in horizons:
        frame = horizon_frame(data, horizon)

        train, test, info = chronological_split(
            frame,
            settings["train_fraction"],
        )

        frames[horizon] = (train, test)

        split_rows.append({
            "horizon_days": horizon,
            "eligible_rows": len(frame),
            **info,
            "first_train_decision": train["decision_time"].min(),
            "last_train_decision": train["decision_time"].max(),
            "last_train_target": train["target_time"].max(),
            "last_test_decision": test["decision_time"].max(),
        })

        folds = expanding_cv(
            train,
            settings["cv_folds"],
        )

        for fold, (tr, va) in enumerate(folds, 1):
            fold_rows.append({
                "horizon_days": horizon,
                "fold": fold,
                "train_rows": len(tr),
                "validation_rows": len(va),
                "purged_rows": int(va[0]) - len(tr),
                "first_train_decision": (
                    train.iloc[tr]["decision_time"].min()
                ),
                "last_train_decision": (
                    train.iloc[tr]["decision_time"].max()
                ),
                "last_train_target": (
                    train.iloc[tr]["target_time"].max()
                ),
                "validation_start": (
                    train.iloc[va]["decision_time"].min()
                ),
                "validation_end": (
                    train.iloc[va]["decision_time"].max()
                ),
            })

        print(
            f"\nPart A | {horizon}d | "
            f"train={len(train)} | test={len(test)}",
            flush=True,
        )

        for order, name in enumerate(names):
            bundle, checkpoint, resumed = train_and_checkpoint(
                name,
                train,
                horizon,
                output_dir / "checkpoints",
                n_splits=settings["cv_folds"],
                random_state=seed,
                n_jobs=settings["n_jobs"],
                verbose=1,
            )

            bundles[horizon, name] = bundle
            best = bundle["cv_results"].iloc[0]

            cv_rows.append({
                "horizon_days": horizon,
                "model": name,
                "model_order": order,
                "cv_mean_f1": best["mean_test_f1"],
                "cv_std_f1": best["std_test_f1"],
                "cv_mean_accuracy": best["mean_test_accuracy"],
                "cv_std_accuracy": best["std_test_accuracy"],
                "cv_mean_balanced_accuracy": best["mean_test_balanced_accuracy"],
                "cv_std_balanced_accuracy": best["std_test_balanced_accuracy"],
                "n_candidates": len(bundle["cv_results"]),
                "best_params": json.dumps(
                    bundle["best_params"],
                    sort_keys=True,
                    default=str,
                ),
                "training_seconds": bundle["training_seconds"],
                "resumed": resumed,
                "checkpoint": checkpoint.relative_to(
                    output_dir
                ).as_posix(),
                "signature": bundle["signature"],
            })

            grid = bundle["cv_results"].copy()

            grid["params"] = grid["params"].map(
                lambda value: json.dumps(
                    value,
                    sort_keys=True,
                    default=str,
                )
            )

            grid.insert(0, "model", name)
            grid.insert(0, "horizon_days", horizon)

            grids.append(grid)

    # Freeze one selected model per horizon using CV results only.
    cv_summary = pd.DataFrame(cv_rows)
    cv_summary["selected_by_cv"] = False

    for horizon in horizons:
        ranking = cv_summary.loc[
            cv_summary["horizon_days"].eq(horizon)
        ].sort_values(
            [
                "cv_mean_balanced_accuracy",
                "cv_mean_accuracy",
                "model_order",
            ],
            ascending=[False, False, True],
            kind="stable",
        )

        cv_summary.loc[
            ranking.index[0], "selected_by_cv"
        ] = True

    selected = cv_summary.loc[
        cv_summary["selected_by_cv"]
    ].copy()

    selected_names = dict(zip(
        selected["horizon_days"],
        selected["model"],
    ))

    signature = _evaluation_signature(
        data, bundles
    )

    run_id = signature[:20]
    report_dir = output_dir / run_id
    report_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(
        cv_summary,
        report_dir / "cv_summary.csv",
    )
    _write_csv(
        selected,
        report_dir / "selected_by_cv.csv",
    )
    _write_csv(
        pd.concat(grids, ignore_index=True),
        report_dir / "cv_results.csv",
    )
    _write_csv(
        pd.DataFrame(split_rows),
        report_dir / "splits.csv",
    )
    _write_csv(
        pd.DataFrame(fold_rows),
        report_dir / "cv_folds.csv",
    )

    print(
        "\nAll 15 pipelines are ready. CV selections are frozen.",
        flush=True,
    )

    # Phase 2: reuse completed predictions or generate them once.
    prediction_cache = (
        output_dir / "evaluations" / f"{run_id}.joblib"
    )

    reused_predictions = prediction_cache.exists()

    if reused_predictions:
        saved = joblib.load(prediction_cache)

        if saved.get("signature") != signature:
            raise ValueError(
                "Final-prediction cache does not match this experiment."
            )

        predictions = saved["predictions"]

        print(
            "Loaded saved final-test predictions.",
            flush=True,
        )

    else:
        groups = []

        for horizon in horizons:
            train, test = frames[horizon]

            for name in names:
                groups.append(
                    model_predictions(
                        bundles[horizon, name],
                        test,
                    )
                )

            groups.append(
                baseline_predictions(
                    train,
                    test,
                    data,
                    horizon,
                )
            )

        predictions = pd.concat(
            groups, ignore_index=True
        )

        _atomic_dump(
            {
                "signature": signature,
                "predictions": predictions,
            },
            prediction_cache,
        )

        print(
            "Saved final-test predictions.",
            flush=True,
        )

    metric_rows = []

    for (horizon, name), group in predictions.groupby(
        ["horizon_days", "model"],
        sort=False,
    ):
        metric_rows.append({
            "horizon_days": horizon,
            "model": name,
            "selected_by_cv": selected_names[horizon] == name,
            "score_type": group["score_type"].iloc[0],
            **evaluate_predictions(group),
        })

    metrics = pd.DataFrame(metric_rows)

    comparison = metrics.merge(
        cv_summary[[
            "horizon_days",
            "model",
            "cv_mean_f1",
            "cv_std_f1",
            "cv_mean_accuracy",
            "cv_std_accuracy",
            "cv_mean_balanced_accuracy",
            "cv_std_balanced_accuracy",
        ]],
        on=["horizon_days", "model"],
        how="left",
        validate="one_to_one",
    )

    _write_csv(
        predictions,
        report_dir / "test_predictions.csv",
    )
    _write_csv(
        comparison,
        report_dir / "comparison.csv",
    )
    _write_csv(
        metrics,
        report_dir / "test_metrics.csv",
    )
    _write_csv(
        metrics[[
            "horizon_days", "model",
            "tn", "fp", "fn", "tp",
        ]],
        report_dir / "confusion_matrices.csv",
    )

    save_evaluation_plots(
        predictions,
        report_dir / "plots",
    )

    manifest = {
        "protocol": "part_a_chronological_purged_expanding",
        "run_id": run_id,
        "signature": signature,
        "config": config,
        "reused_predictions": reused_predictions,
        "completed_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "selected_models": {
            str(h): selected_names[h]
            for h in horizons
        },
        "python": platform.python_version(),
        "packages": {
            package: version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
                "matplotlib",
            )
        },
    }

    (report_dir / "manifest.json").write_text(
        json.dumps(
            manifest,
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    (output_dir / "latest.txt").write_text(
        run_id,
        encoding="utf-8",
    )

    print("\nFinal-test metrics:", flush=True)

    print(
        metrics[[
            "horizon_days",
            "model",
            "selected_by_cv",
            "accuracy",
            "balanced_accuracy",
            "f1",
            "roc_auc",
        ]].to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print(
        f"\nResults saved to: {report_dir}",
        flush=True,
    )

    return {
        "output_dir": report_dir,
        "metrics": metrics,
        "selected_by_cv": selected,
        "reused_predictions": reused_predictions,
    }