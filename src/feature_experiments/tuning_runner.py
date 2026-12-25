
"""Generic fixed-hyperparameter tuning on pre-2024 development data."""

import argparse
import hashlib
import json
import os
import subprocess

from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import numpy as np
import pandas as pd

from joblib import Parallel, delayed
from sklearn.model_selection import ParameterGrid

from src.models import (
    MODEL_NAMES,
    make_pipeline,
    parameter_grid,
)
from src.preprocessing import make_preprocessor

from src.feature_experiments.runner import ROOT

from src.feature_experiments.validation_runner import (
    FEATURE_SETS,
    WINDOW_TYPES,
    validation_config,
)

from src.feature_experiments.feature_set_runner import (
    load_feature_sets,
    prepare_feature_set,
)

from src.feature_experiments.schedule import build_schedule

from src.part_b.data_splitter import (
    horizon_frame,
    walk_forward_blocks,
    walk_forward_split,
)

from src.evaluation import (
    prediction_frame,
    evaluate_predictions,
)


CUTOFF = pd.Timestamp("2024-01-01", tz="UTC")

IDENTITY = [
    "feature_set",
    "model",
    "horizon_days",
    "window_type",
]

INPUT_COLUMNS = [
    "candidate_id",
    *IDENTITY,
    "validation_ba",
    "validation_auc",
]

OUTPUT_COLUMNS = [
    "candidate_id",
    *IDENTITY,
    "best_params",
    "best_cv_ba",
    "best_cv_auc",
    "n_cv_folds",
]

DEFAULT_CANDIDATES = (
    ROOT
    / "results/summary/feature_experiments"
    / "validation/analysis/tuning_candidates.csv"
)

DEFAULT_OUTPUT = (
    ROOT / "results/summary/hyperparameter_tuning"
)


def json_text(value):
    return json.dumps(
        value,
        sort_keys=True,
        allow_nan=False,
    )


def json_safe(value):
    """Convert undefined metrics to JSON null."""

    if isinstance(value, dict):
        return {
            key: json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, np.generic):
        return json_safe(value.item())

    if isinstance(value, float) and not np.isfinite(value):
        return None

    if isinstance(value, pd.Timestamp):
        return value.isoformat()

    return value


def atomic_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = path.with_name(
        f".{path.name}.{uuid4().hex}.tmp"
    )

    try:
        temporary.write_text(
            json.dumps(
                json_safe(payload),
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ),
            encoding="utf-8",
        )

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def atomic_csv(frame, path):
    temporary = path.with_name(
        f".{path.name}.{uuid4().hex}.tmp"
    )

    try:
        frame.to_csv(temporary, index=False)
        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def load_candidates(path, models=None):
    """Support both the agreed schema and Sara's original CSV."""

    frame = pd.read_csv(
        path,
        dtype={"candidate_id": str},
    )

    aliases = {
        "balanced_accuracy": "validation_ba",
        "roc_auc": "validation_auc",
    }

    for original, expected in aliases.items():
        if expected not in frame and original in frame:
            frame[expected] = frame[original]

    required = set(INPUT_COLUMNS) - {"candidate_id"}
    missing = required - set(frame.columns)

    if missing:
        raise ValueError(
            f"Missing candidate columns: {sorted(missing)}"
        )

    if frame[IDENTITY].isna().any().any():
        raise ValueError("Missing candidate identity.")

    horizons = pd.to_numeric(
        frame["horizon_days"],
        errors="raise",
    )

    if not horizons.isin([1, 7, 30]).all():
        raise ValueError("Invalid candidate horizon.")

    frame["horizon_days"] = horizons.astype(int)

    if not frame["model"].isin(MODEL_NAMES).all():
        raise ValueError("Unknown candidate model.")

    if not frame["feature_set"].isin(FEATURE_SETS).all():
        raise ValueError("Unknown candidate feature set.")

    if not frame["window_type"].isin(WINDOW_TYPES).all():
        raise ValueError("Unknown candidate window type.")

    if frame.duplicated(IDENTITY).any():
        raise ValueError("Duplicate candidate configuration.")

    if "candidate_id" not in frame:
        frame["candidate_id"] = frame.apply(
            lambda row: (
                f"{row['model']}__"
                f"{row['horizon_days']}d__"
                f"{row['window_type']}__"
                f"{row['feature_set']}"
            ),
            axis=1,
        )

    if (
        frame["candidate_id"].isna().any()
        or frame["candidate_id"].str.strip().eq("").any()
        or frame["candidate_id"].duplicated().any()
    ):
        raise ValueError("Invalid or duplicate candidate ID.")

    for column in ("validation_ba", "validation_auc"):
        frame[column] = pd.to_numeric(
            frame[column],
            errors="raise",
        )

        defined = frame[column].dropna()

        if not defined.between(0, 1).all():
            raise ValueError(f"Invalid metric: {column}")

    if frame["validation_ba"].isna().any():
        raise ValueError("Undefined candidate validation BA.")

    if models is not None:
        if not set(models).issubset(MODEL_NAMES):
            raise ValueError("Invalid model filter.")

        frame = frame.loc[
            frame["model"].isin(models)
        ]

    if frame.empty:
        raise ValueError("No matching candidates.")

    return frame[INPUT_COLUMNS].reset_index(drop=True)


def parameter_options(model):
    """Include the existing untuned pipeline as option zero."""

    options = [
        {
            "parameter_id": 0,
            "is_default": True,
            "params": {},
        }
    ]

    for index, params in enumerate(
        ParameterGrid(parameter_grid(model)),
        start=1,
    ):
        options.append({
            "parameter_id": index,
            "is_default": False,
            "params": params,
        })

    return options


def prepare_folds(candidate, config, data):
    """Reuse the validation calendar and purged splitting."""

    phase = config["experiments"]["validation"]
    settings = config["splitting"]

    cutoff = pd.to_datetime(
        phase["end_date"],
        utc=True,
    )

    if cutoff != CUTOFF:
        raise ValueError("Unexpected development cutoff.")

    if config.get("active_phase") != "validation":
        raise ValueError("Tuning requires validation phase.")

    if not settings["purge_overlapping_labels"]:
        raise ValueError("Purging must be enabled.")

    blocks = walk_forward_blocks(
        first_test_date=phase["start_date"],
        end_test_date=cutoff,
        final_test_start=(
            cutoff
            - pd.DateOffset(months=settings["test_months"])
        ),
        test_months=settings["test_months"],
        step_months=settings["step_months"],
    )

    schedule, skipped, _ = build_schedule(
        config,
        data,
        blocks,
    )

    horizon = int(candidate["horizon_days"])
    frame = horizon_frame(data, horizon)

    if not frame["target_time"].lt(cutoff).all():
        raise ValueError("Post-cutoff outcomes detected.")

    folds = []

    for block_id, start, end in schedule[horizon]:

        train, test, info = walk_forward_split(
            frame=frame,
            test_start=start,
            test_end=end,
            window_type=candidate["window_type"],
            start_date=settings["start_date"],
            rolling_months=settings["rolling_months"],
        )

        if not train["decision_time"].lt(start).all():
            raise ValueError("Nonchronological training rows.")

        if not train["target_time"].lt(start).all():
            raise ValueError("Overlapping training targets.")

        if not test["target_time"].lt(cutoff).all():
            raise ValueError("Development cutoff violation.")

        folds.append({
            "block_id": block_id,
            "train": train,
            "test": test,
            "info": info,
        })

    if not folds:
        raise ValueError("No eligible development folds.")

    expected_folds = (
        35 if candidate["horizon_days"] == 30 else 36
    )

    if len(folds) != expected_folds:
        raise ValueError(
            f"Unexpected fold count: "
            f"{candidate['candidate_id']} | "
            f"expected={expected_folds}, actual={len(folds)}"
        )

    return folds, skipped


def make_tuning_pipeline(model, features, seed=42):
    """Use the existing model with the selected numeric features."""

    pipeline = make_pipeline(
        model,
        random_state=seed,
    )

    pipeline.set_params(
        prep=make_preprocessor(features, [])
    )

    return pipeline


def evaluate_option(
    candidate,
    features,
    folds,
    option,
    seed=42,
):
    """Fit a fresh pipeline in every chronological fold."""

    started = perf_counter()

    predictions = []
    fold_metrics = []

    for fold in folds:

        train = fold["train"]
        test = fold["test"]

        pipeline = make_tuning_pipeline(
            candidate["model"],
            features,
            seed,
        )

        pipeline.set_params(**option["params"])

        pipeline.fit(
            train[features],
            train["y"],
        )

        if not np.array_equal(pipeline.classes_, [0, 1]):
            raise ValueError("Unexpected classifier classes.")

        X_test = test[features]

        predicted = pipeline.predict(X_test)

        if hasattr(pipeline, "decision_function"):
            scores = pipeline.decision_function(X_test)
            score_type = "decision_function"

        else:
            scores = pipeline.predict_proba(X_test)[:, 1]
            score_type = "probability"

        table = prediction_frame(
            frame=test,
            predicted=predicted,
            scores=scores,
            model=candidate["model"],
            horizon=int(candidate["horizon_days"]),
            score_type=score_type,
        )

        predictions.append(table)

        metrics = evaluate_predictions(table)

        fold_metrics.append({
            "block_id": fold["block_id"],
            **metrics,
            "single_class": test["y"].nunique() == 1,
        })

    pooled = pd.concat(
        predictions,
        ignore_index=True,
    )

    if pooled["decision_time"].duplicated().any():
        raise ValueError("Duplicate validation predictions.")

    metrics = evaluate_predictions(pooled)

    return {
        "parameter_id": option["parameter_id"],
        "is_default": option["is_default"],
        "params": option["params"],
        "n_cv_folds": len(folds),
        "undefined_ba_folds": sum(
            not np.isfinite(row["balanced_accuracy"])
            for row in fold_metrics
        ),
        "undefined_auc_folds": sum(
            not np.isfinite(row["roc_auc"])
            for row in fold_metrics
        ),
        "runtime_seconds": perf_counter() - started,
        **metrics,
        "fold_metrics": fold_metrics,
    }


def rank_options(results):
    """Rank by pooled BA, pooled AUC, then parameter order."""

    frame = pd.DataFrame(results)

    frame["balanced_accuracy"] = pd.to_numeric(
        frame["balanced_accuracy"],
        errors="raise",
    )

    frame["roc_auc"] = pd.to_numeric(
        frame["roc_auc"],
        errors="raise",
    )

    frame = frame.loc[
        np.isfinite(frame["balanced_accuracy"])
    ].copy()

    if frame.empty:
        raise ValueError("No defined pooled BA scores.")

    frame = frame.sort_values(
        [
            "balanced_accuracy",
            "roc_auc",
            "parameter_id",
        ],
        ascending=[False, False, True],
        na_position="last",
        kind="stable",
    ).reset_index(drop=True)

    frame["parameter_rank"] = np.arange(
        1,
        len(frame) + 1,
    )

    return frame


def source_signature():
    """Invalidate checkpoints when relevant code changes."""

    digest = hashlib.sha256()

    files = sorted((ROOT / "src").rglob("*.py"))

    files += [
        ROOT / "configs/feature_sets.yaml",
        ROOT / "configs/feature_experiments.yaml",
    ]

    for path in files:
        digest.update(
            str(path.relative_to(ROOT)).encode()
        )
        digest.update(path.read_bytes())

    return digest.hexdigest()


def candidate_signature(
    candidate,
    features,
    folds,
    config,
    code_signature,
):
    """Hash actual fold data, settings, and dependencies."""

    digest = hashlib.sha256()

    metadata = {
        "candidate": candidate,
        "features": features,
        "config": config,
        "options": parameter_options(candidate["model"]),
        "source_signature": code_signature,
        "selection": "pooled_ba_then_pooled_auc",
        "packages": {
            name: version(name)
            for name in (
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
            )
        },
    }

    digest.update(
        json_text(json_safe(metadata)).encode()
    )

    columns = [
        *features,
        "decision_time",
        "target_time",
        "y",
    ]

    for fold in folds:

        digest.update(
            str(fold["block_id"]).encode()
        )

        digest.update(
            json_text(json_safe(fold["info"])).encode()
        )

        for split in ("train", "test"):

            frame = fold[split][columns]

            digest.update(split.encode())

            digest.update(
                json_text(
                    frame.dtypes.astype(str).tolist()
                ).encode()
            )

            digest.update(
                pd.util.hash_pandas_object(
                    frame,
                    index=False,
                ).to_numpy().tobytes()
            )

    return digest.hexdigest()


def run_option(
    candidate,
    features,
    folds,
    option,
    seed,
    checkpoint_dir,
    signature,
    resume,
):
    path = checkpoint_dir / (
        f"{signature}_{option['parameter_id']}.json"
    )

    if resume and path.exists():

        payload = json.loads(
            path.read_text(encoding="utf-8")
        )

        if (
            payload["signature"] != signature
            or payload["result"]["params"] != option["params"]
            or payload["result"]["parameter_id"]
            != option["parameter_id"]
            or payload["result"]["n_cv_folds"] != len(folds)
        ):
            raise ValueError("Checkpoint mismatch.")

        return payload["result"]

    result = evaluate_option(
        candidate,
        features,
        folds,
        option,
        seed,
    )

    atomic_json(
        path,
        {
            "signature": signature,
            "result": result,
        },
    )

    return result


def git_revision():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            text=True,
        ).strip()

    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def run_tuning(
    candidates_path=DEFAULT_CANDIDATES,
    models=None,
    output_dir=DEFAULT_OUTPUT,
    n_jobs=1,
    resume=False,
    dry_run=False,
):
    started = perf_counter()

    if n_jobs < 1:
        raise ValueError("n_jobs must be positive.")

    candidates = load_candidates(
        candidates_path,
        models,
    )

    feature_sets = load_feature_sets()

    planned_fits = 0

    for candidate in candidates.to_dict("records"):

        folds = (
            35
            if candidate["horizon_days"] == 30
            else 36
        )

        planned_fits += folds * len(
            parameter_options(candidate["model"])
        )

    print("Candidates:", len(candidates))
    print("Expected fits:", planned_fits)
    print("Models:", sorted(candidates["model"].unique()))

    if dry_run:
        print(candidates.to_string(index=False))
        print("Dry run: no models fitted.")
        return

    output_dir = Path(output_dir)

    if output_dir.exists() and not resume:
        raise FileExistsError(
            f"Output exists: {output_dir}. Use --resume."
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    code_signature = source_signature()

    checkpoint_dir = output_dir / "checkpoints"

    best_rows = []
    detailed_rows = []
    default_rows = []
    fold_rows = []
    fold_score_rows = []

    data_cache = {}

    manifest = {
        "status": "running",
        "git_revision": git_revision(),
        "source_signature": code_signature,
        "candidate_file": str(candidates_path),
        "candidate_file_sha256": hashlib.sha256(
            Path(candidates_path).read_bytes()
        ).hexdigest(),
        "candidate_ids": candidates["candidate_id"].tolist(),
        "models": sorted(candidates["model"].unique()),
        "cutoff": CUTOFF.isoformat(),
        "protocol": "fixed_pre2024_walk_forward",
        "selection": "pooled_ba_then_pooled_auc",
        "planned_fits": planned_fits,
        "completed_fits": 0,
        "completed_candidates": 0,
        "random_state": 42,
        "n_jobs": n_jobs,
        "feature_sets": {
            name: feature_sets[name]["features"]
            for name in candidates["feature_set"].unique()
        },
        "parameter_grids": {
            name: parameter_grid(name)
            for name in candidates["model"].unique()
        },
        "config": validation_config("rolling"),
        "failed_candidates": [],
        "undefined_ba_folds": 0,
        "undefined_auc_folds": 0,
    }

    manifest_path = output_dir / "manifest.json"

    if resume and manifest_path.exists():

        previous = json.loads(
            manifest_path.read_text(encoding="utf-8")
        )

        for key in (
            "candidate_file_sha256",
            "candidate_ids",
            "source_signature",
            "protocol",
        ):
            if previous.get(key) != manifest[key]:
                raise ValueError(
                    f"Resume manifest mismatch: {key}"
                )

    atomic_json(manifest_path, manifest)

    try:

        for index, candidate in enumerate(
            candidates.to_dict("records"),
            start=1,
        ):

            print(
                f"\n[{index}/{len(candidates)}] "
                f"{candidate['candidate_id']}",
                flush=True,
            )

            config = validation_config(
                candidate["window_type"]
            )

            features = feature_sets[
                candidate["feature_set"]
            ]["features"]

            set_name = candidate["feature_set"]

            if set_name not in data_cache:

                data_cache[set_name] = prepare_feature_set(
                    config,
                    features,
                )

            data = data_cache[set_name]

            folds, skipped = prepare_folds(
                candidate,
                config,
                data,
            )


            signature = candidate_signature(
                candidate,
                features,
                folds,
                config,
                code_signature,
            )

            options = parameter_options(
                candidate["model"]
            )

            seed = config["project"]["random_state"]

            results = Parallel(
                n_jobs=n_jobs,
                verbose=5,
            )(
                delayed(run_option)(
                    candidate,
                    features,
                    folds,
                    option,
                    seed,
                    checkpoint_dir,
                    signature,
                    resume,
                )
                for option in options
            )

            ranked = rank_options(results)

            best = ranked.iloc[0]

            identity = {
                key: candidate[key]
                for key in ["candidate_id", *IDENTITY]
            }

            best_rows.append({
                **identity,
                "best_params": json_text(best["params"]),
                "best_cv_ba": best["balanced_accuracy"],
                "best_cv_auc": best["roc_auc"],
                "n_cv_folds": best["n_cv_folds"],
            })

            ranks = dict(zip(
                ranked["parameter_id"],
                ranked["parameter_rank"],
            ))

            for result in results:

                row = {
                    **identity,
                    **{
                        key: value
                        for key, value in result.items()
                        if key not in ("params", "fold_metrics")
                    },
                    "params": json_text(result["params"]),
                    "parameter_rank": ranks.get(
                        result["parameter_id"]
                    ),
                }

                detailed_rows.append(row)

                if result["is_default"]:
                    default_rows.append(row)

                for metrics in result["fold_metrics"]:

                    fold_score_rows.append({
                        **identity,
                        "parameter_id": result["parameter_id"],
                        **metrics,
                    })

            for fold in folds:

                fold_rows.append({
                    **identity,
                    "block_id": fold["block_id"],
                    **fold["info"],
                    "status": "eligible",
                    "last_train_target": (
                        fold["train"]["target_time"].max()
                    ),
                    "last_validation_target": (
                        fold["test"]["target_time"].max()
                    ),
                    "validation_classes": (
                        fold["test"]["y"].nunique()
                    ),
                })

            for item in skipped:

                if (
                    item["horizon_days"]
                    == candidate["horizon_days"]
                ):
                    fold_rows.append({
                        **identity,
                        **item,
                        "status": "skipped",
                    })

            manifest["completed_candidates"] = index

            manifest["completed_fits"] += (
                len(folds) * len(options)
            )

            manifest["undefined_ba_folds"] += sum(
                result["undefined_ba_folds"]
                for result in results
            )

            manifest["undefined_auc_folds"] += sum(
                result["undefined_auc_folds"]
                for result in results
            )

            outputs = {
                "best_parameters.csv": pd.DataFrame(
                    best_rows,
                    columns=OUTPUT_COLUMNS,
                ),
                "tuning_results.csv": pd.DataFrame(
                    detailed_rows
                ),
                "default_reference.csv": pd.DataFrame(
                    default_rows
                ),
                "fold_definitions.csv": pd.DataFrame(
                    fold_rows
                ),
                "fold_scores.csv": pd.DataFrame(
                    fold_score_rows
                ),
            }

            for filename, frame in outputs.items():

                atomic_csv(
                    frame,
                    output_dir / filename,
                )

            atomic_json(manifest_path, manifest)

            print(
                f"Best BA: {best['balanced_accuracy']:.6f}"
                f" | AUC: {best['roc_auc']:.6f}"
                f" | Params: {best['params']}",
                flush=True,
            )

        manifest["status"] = "completed"

    except BaseException as error:

        manifest["status"] = "interrupted"

        manifest["failed_candidates"].append({
            "candidate_id": candidate["candidate_id"],
            "error": str(error),
        })

        raise

    finally:

        manifest["runtime_seconds"] = (
            perf_counter() - started
        )

        atomic_json(manifest_path, manifest)

    print("\nTuning completed.")
    print("Results:", output_dir)


def main():

    parser = argparse.ArgumentParser(
        description=(
            "Tune fixed hyperparameters on pre-2024 "
            "purged chronological development folds."
        )
    )

    parser.add_argument(
        "--candidates",
        type=Path,
        default=DEFAULT_CANDIDATES,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        choices=MODEL_NAMES,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--n-jobs",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--resume",
        action="store_true",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    run_tuning(
        candidates_path=args.candidates,
        models=args.models,
        output_dir=args.output_dir,
        n_jobs=args.n_jobs,
        resume=args.resume,
        dry_run=args.dry_run,
    )


if __name__ == "__main__":
    main()

