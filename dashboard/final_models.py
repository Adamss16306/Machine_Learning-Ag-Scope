"""Load verified final deployment models for inference."""

import hashlib
import json
from pathlib import Path

import pandas as pd

from src.model_export import load_model, predict_model
from src.feature_experiments.feature_set_runner import load_feature_sets
from src.feature_experiments.evaluation_runner import (
    load_selected_configurations,
    parse_parameters,
)

from dashboard.final_features import prepare_final_features


ROOT = Path(__file__).resolve().parents[1]

FINAL_MODELS_DIR = ROOT / "results/final_models"

SELECTION_PATH = (
    ROOT / "results/summary/hyperparameter_tuning"
    / "combined/selected_configurations.csv"
)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def selection_hash_matches(path, expected):
    """Verify selection bytes across LF and CRLF checkouts."""
    raw = Path(path).read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    crlf = lf.replace(b"\n", b"\r\n")

    return any(
        hashlib.sha256(content).hexdigest() == expected
        for content in (raw, lf, crlf)
    )


def read_final_manifest(
    directory=FINAL_MODELS_DIR,
    selection_path=SELECTION_PATH,
):
    """Validate the completed deployment manifest."""
    directory = Path(directory)

    manifest_path = directory / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Final models have not been exported yet."
        )

    manifest = json.loads(manifest_path.read_text())

    if (
        manifest.get("schema_version") != 2
        or manifest.get("phase") != "final_deployment"
        or manifest.get("status") != "completed"
        or manifest.get("planned_models") != 15
        or manifest.get("completed_models") != 15
        or manifest.get("hyperparameter_tuning") is not False
        or manifest.get("train_only_preprocessing") is not True
    ):
        raise ValueError("Invalid final deployment manifest.")

    if not selection_hash_matches(selection_path, manifest["selection_sha256"]):
        raise ValueError("Approved configuration hash mismatch.")

    selected = load_selected_configurations(selection_path)
    models = pd.read_csv(
        directory / "model_manifest.csv",
        dtype={"candidate_id": str},
    )

    keys = ["model", "horizon_days"]

    if len(models) != 15 or models.duplicated(keys).any():
        raise ValueError("Expected 15 unique final models.")

    if not models["status"].eq("verified").all():
        raise ValueError("Unverified final model detected.")

    expected = set(selected[keys].itertuples(index=False, name=None))
    actual = set(models[keys].itertuples(index=False, name=None))

    if expected != actual:
        raise ValueError("Final model coverage mismatch.")

    return manifest, models, selected


def load_final_models(
    directory=FINAL_MODELS_DIR,
    selection_path=SELECTION_PATH,
):
    """Load trusted, verified deployment artifacts."""
    directory = Path(directory)

    manifest, models, selected = read_final_manifest(
        directory, selection_path
    )

    registry = load_feature_sets()
    artifacts = {}

    for row in models.to_dict("records"):
        model = row["model"]
        horizon = int(row["horizon_days"])

        candidate = selected.loc[
            selected["model"].eq(model)
            & selected["horizon_days"].eq(horizon)
        ].iloc[0]

        features = list(
            registry[candidate["feature_set"]]["features"]
        )

        path = directory / f"{horizon}d_{model}.joblib"

        if not path.is_file():
            raise FileNotFoundError(f"Missing model: {path.name}")

        if file_sha256(path) != row["sha256"]:
            raise ValueError(f"Checksum mismatch: {path.name}")

        artifact = load_model(path)
        metadata = artifact["metadata"]

        expected = {
            "artifact_type": "final_deployment",
            "model_name": model,
            "horizon_days": horizon,
            "candidate_id": candidate["candidate_id"],
            "feature_set": candidate["feature_set"],
            "window_type": candidate["window_type"],
            "training_cutoff": manifest["training_cutoff"],
            "selection_sha256": manifest["selection_sha256"],
            "dataset_sha256": manifest["dataset_sha256"],
            "signature": row["signature"],
            "best_params": parse_parameters(candidate["best_params"]),
        }

        for key, value in expected.items():
            if metadata.get(key) != value:
                raise ValueError(
                    f"Metadata mismatch: {path.name} ({key})"
                )

        if (
            artifact["schema_version"] != 2
            or artifact["features"] != features
            or metadata.get("features") != features
            or json.loads(row["features"]) != features
        ):
            raise ValueError(f"Feature schema mismatch: {path.name}")

        artifacts[(model, horizon)] = artifact

    return manifest, artifacts


def predict_final_model(artifact, bars, as_of=None):
    """Generate predictions without fitting or tuning."""
    features = artifact["features"]

    data = prepare_final_features(
        bars, features, as_of=as_of
    )

    predictions = predict_model(
        artifact, data[features]
    )

    return data, predictions
