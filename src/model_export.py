"""Export fitted Part A pipelines and verify prediction round trips."""

import hashlib
import os
from pathlib import Path
from uuid import uuid4

import joblib
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_is_fitted

from src.feature_engineering import FEATURES


def _validate_artifact(artifact):
    """Validate legacy and selected-feature model artifacts."""
    if (
        not isinstance(artifact, dict)
        or artifact.get("schema_version") not in (1, 2)
    ):
        raise ValueError("Unsupported exported model format.")

    features = artifact.get("features")

    if (
        not isinstance(features, list)
        or not features
        or any(
            not isinstance(name, str) or not name.strip()
            for name in features
        )
        or len(features) != len(set(features))
    ):
        raise ValueError("Invalid exported feature schema.")

    if artifact["schema_version"] == 1:
        if features != list(FEATURES):
            raise ValueError(
                "Exported features do not match the project schema."
            )

    pipeline = artifact["pipeline"]
    check_is_fitted(pipeline)

    if not np.array_equal(pipeline.classes_, [0, 1]):
        raise ValueError(
            "The fitted model must use classes 0 and 1."
        )

    if list(pipeline.feature_names_in_) != features:
        raise ValueError(
            "The fitted pipeline has a different input schema."
        )

def load_model(path):
    """Load an exported bundle without fitting its pipeline."""
    artifact = joblib.load(Path(path))
    _validate_artifact(artifact)
    return artifact


def predict_model(artifact, data):
    """Predict using the feature schema stored in the artifact."""
    _validate_artifact(artifact)

    if (
        not isinstance(data, pd.DataFrame)
        or data.empty
        or not data.columns.is_unique
    ):
        raise ValueError(
            "Expected a nonempty DataFrame with unique columns."
        )

    features = artifact["features"]
    missing = set(features) - set(data.columns)

    if missing:
        raise ValueError(
            f"Missing input features: {sorted(missing)}"
        )

    # Preserve the feature order used during training.
    X = data.loc[:, features]
    pipeline = artifact["pipeline"]
    predicted = pipeline.predict(X)

    if hasattr(pipeline, "decision_function"):
        scores = pipeline.decision_function(X)
        score_type = "decision_function"
    else:
        scores = pipeline.predict_proba(X)[:, 1]
        score_type = "probability"

    if (
        not np.isin(predicted, [0, 1]).all()
        or not np.isfinite(scores).all()
    ):
        raise ValueError(
            "The model returned invalid predictions or scores."
        )

    return pd.DataFrame({
        "prediction": predicted,
        "score": scores,
        "score_type": score_type,
    }, index=data.index)
def export_pipeline(
    checkpoint,
    path,
    sample,
    metadata,
    importance=None,
):
    """Save a fitted pipeline after verifying its loaded predictions."""
    for key in ("model_name", "horizon_days", "signature"):
        if metadata.get(key) != checkpoint.get(key):
            raise ValueError(
                f"Export metadata does not match checkpoint: {key}"
            )

    features = list(checkpoint["features"])
    schema_version = checkpoint.get("schema_version", 1)

    artifact = {
        "schema_version": schema_version,
        "pipeline": checkpoint["pipeline"],
        "features": features,
        "metadata": dict(metadata),
        "feature_importance": importance,
    }

    expected = predict_model(artifact, sample)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.parent / f".{uuid4().hex[:12]}.tmp"

    try:
        joblib.dump(artifact, temporary, compress=3)

        loaded = load_model(temporary)
        actual = predict_model(loaded, sample)

        if not np.array_equal(
            expected["prediction"],
            actual["prediction"],
        ):
            raise ValueError(
                "Predictions changed after saving and loading."
            )

        if (
            not expected["score_type"].equals(
                actual["score_type"]
            )
            or not np.allclose(
                expected["score"],
                actual["score"],
                rtol=1e-12,
                atol=1e-12,
            )
        ):
            raise ValueError(
                "Prediction scores changed after saving and loading."
            )

        size = temporary.stat().st_size

        if size <= 0:
            raise ValueError("The exported model file is empty.")

        digest = hashlib.sha256(
            temporary.read_bytes()
        ).hexdigest()

        # Publish only after the round-trip checks pass.
        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)

    return {
        "file": path.name,
        "bytes": size,
        "size_mib": size / (1024 ** 2),
        "sha256": digest,
        "verification_rows": len(sample),
        "predictions_match": True,
        "scores_match": True,
        "score_type": actual["score_type"].iloc[0],
    }


def run_model_export(
    config,
    features_path,
    part_a_dir,
    importance_dir,
    output_dir,
):
    """Package all 15 fitted models using the saved Part A reports."""
    import json
    import shutil

    from src.data_splitter import (
        horizon_frame,
        chronological_split,
    )
    from src.experiments import _read_features
    from src.models import MODEL_NAMES, parameter_grid
    from src.training import _signature
    from src.visualization import select_cv_winners

    part_a_dir = Path(part_a_dir).resolve()
    importance_dir = Path(importance_dir).resolve()
    output_dir = Path(output_dir).resolve()

    for source_dir in (part_a_dir, importance_dir):
        if (
            output_dir.is_relative_to(source_dir)
            or source_dir.is_relative_to(output_dir)
        ):
            raise ValueError(
                "Exports need a separate output directory."
            )

    run_id = (
        (part_a_dir / "latest.txt")
        .read_text(encoding="utf-8")
        .strip()
    )

    if (
        len(run_id) != 20
        or any(c not in "0123456789abcdef" for c in run_id)
    ):
        raise ValueError("Invalid Part A run identifier.")

    source = part_a_dir / run_id
    importance_source = importance_dir / run_id

    manifest = json.loads(
        (source / "manifest.json").read_text(encoding="utf-8")
    )

    importance_manifest = json.loads(
        (importance_source / "manifest.json")
        .read_text(encoding="utf-8")
    )

    if (
        manifest["run_id"] != run_id
        or importance_manifest["part_a_run_id"] != run_id
    ):
        raise ValueError(
            "Part A and importance reports must belong to the same run."
        )

    original = manifest["config"]
    settings = original["part_a"]
    horizons = original["targets"]["horizons"]
    seed = original["project"]["random_state"]

    summary = pd.read_csv(source / "cv_summary.csv")

    expected = {
        (h, name)
        for h in (1, 7, 30)
        for name in MODEL_NAMES
    }

    pairs = list(zip(
        summary["horizon_days"],
        summary["model"],
    ))

    if (
        len(pairs) != 15
        or set(pairs) != expected
        or set(horizons) != {1, 7, 30}
    ):
        raise ValueError(
            "Expected exactly 15 Part A model/horizon combinations."
        )

    winners = select_cv_winners(summary)
    frozen = pd.read_csv(source / "selected_by_cv.csv")
    keys = ["horizon_days", "model", "signature"]

    def selection(frame):
        return (
            frame[keys]
            .sort_values("horizon_days")
            .reset_index(drop=True)
        )

    if not selection(winners).equals(selection(frozen)):
        raise ValueError(
            "CV selection differs from the frozen Part A winners."
        )

    selected = set(zip(
        winners["horizon_days"],
        winners["model"],
    ))

    metrics = pd.read_csv(source / "test_metrics.csv")

    if metrics.duplicated(["horizon_days", "model"]).any():
        raise ValueError("Duplicate evaluation metadata.")

    metric_pairs = set(zip(
        metrics["horizon_days"],
        metrics["model"],
    ))

    if not expected.issubset(metric_pairs):
        raise ValueError(
            "Evaluation metadata is missing for one or more models."
        )

    importance = pd.read_csv(
        importance_source / "feature_importance.csv"
    )

    if set(zip(
        importance["horizon_days"],
        importance["model"],
    )) != selected:
        raise ValueError(
            "Importance reports must describe the CV winners."
        )

    if not importance["part_a_run_id"].eq(run_id).all():
        raise ValueError(
            "Importance rows refer to a different Part A run."
        )

    for _, group in importance.groupby(
        ["horizon_days", "model"]
    ):
        if (
            len(group) != len(FEATURES)
            or set(group["feature"]) != set(FEATURES)
        ):
            raise ValueError(
                "Importance report has an incomplete feature list."
            )

    if not np.isfinite(importance["importance_mean"]).all():
        raise ValueError("Importance values must be finite.")

    data = _read_features(features_path, horizons)

    frames = {
        h: chronological_split(
            horizon_frame(data, h),
            settings["train_fraction"],
        )
        for h in horizons
    }

    ready = []

    # Check all checkpoints before writing any exported models.
    for row in summary.itertuples(index=False):
        h = int(row.horizon_days)
        name = row.model
        train, test, _ = frames[h]

        signature = _signature(
            name,
            train,
            h,
            settings["cv_folds"],
            seed,
            settings["n_jobs"],
            parameter_grid(name),
        )

        if signature != row.signature:
            raise ValueError(
                f"{h}d {name}: training inputs or environment changed."
            )

        checkpoint_path = (
            part_a_dir / row.checkpoint
        ).resolve()

        if not checkpoint_path.is_relative_to(part_a_dir):
            raise ValueError(
                "Checkpoint path must stay inside the Part A directory."
            )

        checkpoint = joblib.load(checkpoint_path)

        for key, value in (
            ("signature", signature),
            ("model_name", name),
            ("horizon_days", h),
        ):
            if checkpoint.get(key) != value:
                raise ValueError(
                    f"Checkpoint metadata mismatch: {key}"
                )

        evaluation = metrics.loc[
            metrics["horizon_days"].eq(h)
            & metrics["model"].eq(name)
        ].iloc[0]

        if int(evaluation["n_rows"]) != len(test):
            raise ValueError(
                "Saved evaluation row count differs from the Part A split."
            )

        is_winner = (h, name) in selected

        feature_rows = importance.loc[
            importance["horizon_days"].eq(h)
            & importance["model"].eq(name)
        ]

        feature_records = (
            json.loads(
                feature_rows.to_json(
                    orient="records",
                    double_precision=15,
                )
            )
            if is_winner else None
        )

        metadata = {
            "part_a_run_id": run_id,
            "model_name": name,
            "horizon_days": h,
            "signature": signature,
            "best_params": checkpoint["best_params"],
            "selected_by_cv": is_winner,
            "cv_scores": {
                "mean_f1": row.cv_mean_f1,
                "std_f1": row.cv_std_f1,
                "mean_accuracy": row.cv_mean_accuracy,
                "std_accuracy": row.cv_std_accuracy,
            },
            "test_metrics": json.loads(
                evaluation.to_json(double_precision=15)
            ),
            "training": {
                "rows": len(train),
                "first_decision": (
                    train["decision_time"].min().isoformat()
                ),
                "last_decision": (
                    train["decision_time"].max().isoformat()
                ),
                "cv_folds": settings["cv_folds"],
            },
            "environment": {
                "python": manifest["python"],
                "packages": manifest["packages"],
            },
            "input": (
                "Prepared FEATURES; hour and day_of_week must be strings."
            ),
            "importance_status": (
                "included"
                if is_winner
                else "not_computed_for_nonwinner"
            ),
        }

        # Use training rows for serialization verification.
        positions = np.linspace(
            0,
            len(train) - 1,
            min(32, len(train)),
            dtype=int,
        )

        sample = train.iloc[positions][FEATURES]

        ready.append((
            checkpoint,
            sample,
            metadata,
            feature_records,
        ))

    report = output_dir / run_id
    records = []

    for checkpoint, sample, metadata, feature_records in ready:
        h = metadata["horizon_days"]
        name = metadata["model_name"]
        path = report / f"{h}d_{name}.joblib"

        record = export_pipeline(
            checkpoint,
            path,
            sample,
            metadata,
            feature_records,
        )

        path.with_suffix(".json").write_text(
            json.dumps(
                metadata,
                indent=2,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        records.append({
            "horizon_days": h,
            "model": name,
            **record,
        })

        print(
            f"{h:2d}d | {name:14s} | "
            f"{record['size_mib']:.3f} MiB | verified",
            flush=True,
        )

    files = pd.DataFrame(records)

    files.to_csv(
        report / "model_manifest.csv",
        index=False,
    )

    reports_to_copy = (
        (
            "evaluation",
            source,
            [
                "cv_summary.csv",
                "selected_by_cv.csv",
                "test_metrics.csv",
                "splits.csv",
                "manifest.json",
            ],
        ),
        (
            "feature_importance",
            importance_source,
            [
                p.name
                for p in importance_source.iterdir()
                if p.is_file()
                and p.suffix in {".csv", ".png", ".json"}
            ],
        ),
    )

    for folder, origin, names in reports_to_copy:
        destination = report / folder
        destination.mkdir(exist_ok=True)

        for name in names:
            shutil.copy2(
                origin / name,
                destination / name,
            )

    export_manifest = {
        "schema_version": 1,
        "part_a_run_id": run_id,
        "model_count": len(files),
        "features": list(FEATURES),
        "environment": {
            "python": manifest["python"],
            "packages": manifest["packages"],
        },
        "verification_data": (
            "Up to 32 evenly spaced retained training rows per horizon."
        ),
        "retrained": False,
        "test_reevaluated": False,
        "importance_scope": (
            "CV winners from Card 3 only; other models store None."
        ),
        "completed_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
    }

    (report / "manifest.json").write_text(
        json.dumps(export_manifest, indent=2),
        encoding="utf-8",
    )

    (output_dir / "latest.txt").write_text(
        run_id,
        encoding="utf-8",
    )

    print(
        f"\nExported {len(files)} models; "
        f"total {files['size_mib'].sum():.3f} MiB"
    )
    print(f"Saved to: {report}")

    return {
        "output_dir": report,
        "models": files,
    }