
"""Train and export approved final deployment models."""

import argparse
import hashlib
import json
import platform

from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import pandas as pd

from src.feature_experiments.runner import load_config, ROOT
from src.feature_experiments.feature_set_runner import (
    prepare_feature_set,
)
from src.feature_experiments.evaluation_runner import (
    load_selected_configurations,
    make_selected_pipeline,
    parse_parameters,
)
from src.part_b.data_splitter import horizon_frame
from src.model_export import export_pipeline


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def deployment_config(cutoff):
    """Create an isolated configuration for final training."""
    cutoff = pd.to_datetime(cutoff, utc=True)

    if pd.isna(cutoff):
        raise ValueError("A valid training cutoff is required.")

    config = deepcopy(load_config())

    start = pd.to_datetime(
        config["splitting"]["start_date"],
        utc=True,
    )

    if cutoff <= start:
        raise ValueError("Cutoff must be after the training start.")

    config["active_phase"] = "final_deployment"

    config["experiments"]["final_deployment"] = {
        "start_date": start.isoformat(),
        "end_date": cutoff.isoformat(),
    }

    config["training"]["hyperparameter_tuning"] = False

    return config, cutoff


def select_training_rows(frame, config, cutoff, window_type):
    """Select eligible training rows with fully observed labels."""
    settings = config["splitting"]

    start = pd.to_datetime(
        settings["start_date"],
        utc=True,
    )

    if window_type == "rolling":
        start = max(
            start,
            cutoff - pd.DateOffset(
                months=settings["rolling_months"]
            ),
        )
    elif window_type != "expanding":
        raise ValueError(f"Unknown window type: {window_type}")

    train = frame.loc[
        (frame["decision_time"] >= start)
        & (frame["decision_time"] < cutoff)
        & (frame["target_time"] < cutoff)
    ].copy()

    if train.empty:
        raise ValueError("No eligible final training rows.")

    if set(train["y"].unique()) != {0, 1}:
        raise ValueError("Final training requires both classes.")

    return train, start


def environment_metadata():
    """Record the environment used to fit exported models."""
    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "python": platform.python_version(),
        "packages": {
            name: version(name)
            for name in [
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
            ]
        },
    }


def write_json(path, content):
    Path(path).write_text(
        json.dumps(
            content,
            indent=2,
            default=str,
            allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )


def run_final_export(
    selected_path,
    cutoff,
    output_dir,
    approved_selection_sha256,
):
    """Fit and publish one model per approved model-horizon pair."""
    selected_path = Path(selected_path)
    output_dir = Path(output_dir).resolve()

    if output_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {output_dir}"
        )

    selection_hash = file_sha256(selected_path)

    if selection_hash != approved_selection_sha256:
        raise ValueError("Approved selection SHA256 does not match.")

    selected = load_selected_configurations(selected_path)

    if file_sha256(selected_path) != selection_hash:
        raise ValueError("Selection file changed during validation.")

    config, cutoff = deployment_config(cutoff)

    environment = environment_metadata()

    data_path = ROOT / config["data"]["path"]
    dataset_hash = file_sha256(data_path)

    feature_cache = {}
    manifest_rows = []
    started = perf_counter()

    output_dir.parent.mkdir(parents=True, exist_ok=True)

    with TemporaryDirectory(
        prefix=".final_export_",
        dir=output_dir.parent,
    ) as temp_dir:

        staging = Path(temp_dir) / "export"
        staging.mkdir()

        for index, candidate in enumerate(
            selected.to_dict("records"),
            start=1,
        ):
            model_name = candidate["model"]
            horizon = int(candidate["horizon_days"])
            feature_set = candidate["feature_set"]
            window_type = candidate["window_type"]

            pipeline, features = make_selected_pipeline(
                candidate, config
            )
            features = list(features)

            if feature_set not in feature_cache:
                feature_cache[feature_set] = prepare_feature_set(
                    config, features
                )

            data = feature_cache[feature_set]

            if not all(feature in data.columns for feature in features):
                raise ValueError("Missing prepared features.")

            prepared_features = [
                column for column in data.columns
                if column in features
            ]

            if prepared_features != features:
                raise ValueError("Prepared feature order mismatch.")

            frame = horizon_frame(data, horizon)

            train, window_start = select_training_rows(
                frame,
                config,
                cutoff,
                window_type,
            )

            X_train = train.loc[:, features]
            y_train = train["y"]

            fit_started = perf_counter()
            pipeline.fit(X_train, y_train)
            training_seconds = perf_counter() - fit_started

            metadata = {
                "artifact_type": "final_deployment",
                "model_name": model_name,
                "horizon_days": horizon,
                "candidate_id": candidate["candidate_id"],
                "feature_set": feature_set,
                "features": features,
                "window_type": window_type,
                "window_start": window_start.isoformat(),
                "training_cutoff": cutoff.isoformat(),
                "first_training_decision": (
                    train["decision_time"].min().isoformat()
                ),
                "last_training_decision": (
                    train["decision_time"].max().isoformat()
                ),
                "last_training_target": (
                    train["target_time"].max().isoformat()
                ),
                "training_rows": len(train),
                "training_up": int(y_train.sum()),
                "training_down": int(len(train) - y_train.sum()),
                "best_params": parse_parameters(
                    candidate["best_params"]
                ),
                "best_cv_ba": float(candidate["best_cv_ba"]),
                "best_cv_auc": float(candidate["best_cv_auc"]),
                "n_cv_folds": int(candidate["n_cv_folds"]),
                "random_state": config["project"]["random_state"],
                "selection_sha256": selection_hash,
                "dataset_sha256": dataset_hash,
                "environment": environment,
                "training_seconds": training_seconds,
                "train_only_preprocessing": True,
                "hyperparameter_tuning": False,
            }

            metadata["signature"] = hashlib.sha256(
                json.dumps(
                    metadata,
                    sort_keys=True,
                    default=str,
                ).encode("utf-8")
            ).hexdigest()

            checkpoint = {
                "schema_version": 2,
                "model_name": model_name,
                "horizon_days": horizon,
                "signature": metadata["signature"],
                "features": features,
                "pipeline": pipeline,
            }

            filename = f"{horizon}d_{model_name}.joblib"

            sample = X_train.tail(min(32, len(X_train)))

            verification = export_pipeline(
                checkpoint,
                staging / filename,
                sample,
                metadata,
            )

            write_json(
                staging / f"{horizon}d_{model_name}.json",
                {
                    **metadata,
                    "verification": verification,
                },
            )

            manifest_rows.append({
                "candidate_id": candidate["candidate_id"],
                "model": model_name,
                "horizon_days": horizon,
                "feature_set": feature_set,
                "features": json.dumps(features),
                "window_type": window_type,
                "training_cutoff": cutoff.isoformat(),
                "training_rows": len(train),
                "training_seconds": training_seconds,
                "signature": metadata["signature"],
                **verification,
                "status": "verified",
            })

            print(
                f"[{index}/{len(selected)}] "
                f"{model_name} | {horizon}d | "
                f"rows={len(train)} | verified"
            )

        if len(manifest_rows) != len(selected):
            raise RuntimeError("Incomplete final model export.")

        if file_sha256(data_path) != dataset_hash:
            raise RuntimeError("Dataset changed during training.")

        if file_sha256(selected_path) != selection_hash:
            raise RuntimeError("Selection file changed during training.")

        pd.DataFrame(manifest_rows).to_csv(
            staging / "model_manifest.csv",
            index=False,
        )

        selected.to_csv(
            staging / "selected_configurations.csv",
            index=False,
        )

        write_json(
            staging / "manifest.json",
            {
                "schema_version": 2,
                "phase": "final_deployment",
                "status": "completed",
                "training_cutoff": cutoff.isoformat(),
                "selection_sha256": selection_hash,
                "dataset_sha256": dataset_hash,
                "environment": environment,
                "planned_models": len(selected),
                "completed_models": len(manifest_rows),
                "train_only_preprocessing": True,
                "hyperparameter_tuning": False,
                "retrained_for_deployment": True,
                "verification_uses_training_rows": True,
                "runtime_seconds": perf_counter() - started,
                "config": config,
            },
        )

        if output_dir.exists():
            raise FileExistsError(
                f"Output directory already exists: {output_dir}"
            )

        staging.rename(output_dir)

    print("Final models exported to:", output_dir)

    return pd.DataFrame(manifest_rows)


def main():
    parser = argparse.ArgumentParser(
        description="Export approved final deployment models."
    )

    parser.add_argument("--selected", required=True)
    parser.add_argument("--cutoff")
    parser.add_argument("--output")
    parser.add_argument("--approved-selection-sha256")

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-input", action="store_true")
    mode.add_argument("--run", action="store_true")

    args = parser.parse_args()

    if args.check_input:
        selected = load_selected_configurations(args.selected)

        print("Validated configurations:", len(selected))
        print("Selection SHA256:", file_sha256(args.selected))
        print("No models trained.")
        return

    if not all([
        args.cutoff,
        args.output,
        args.approved_selection_sha256,
    ]):
        parser.error(
            "--run requires --cutoff, --output, "
            "and --approved-selection-sha256"
        )

    run_final_export(
        selected_path=args.selected,
        cutoff=args.cutoff,
        output_dir=args.output,
        approved_selection_sha256=args.approved_selection_sha256,
    )


if __name__ == "__main__":
    main()
