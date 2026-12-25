"""Read published evaluation and approved tuning results."""

import json
from pathlib import Path

import pandas as pd

from dashboard.final_models import (
    SELECTION_PATH,
    selection_hash_matches,
)

from src.feature_experiments.evaluation_runner import (
    load_selected_configurations,
)


ROOT = Path(__file__).resolve().parents[1]

EVALUATION_DIR = (
    ROOT / "results/summary/feature_experiments"
    / "further_evaluation/selected_run"
)

COMBINED_DIR = (
    ROOT / "results/summary/hyperparameter_tuning/combined"
)


def read_approved_configurations():
    """Read the 15 approved configurations without training."""
    return load_selected_configurations(SELECTION_PATH)


def read_further_evaluation(directory=EVALUATION_DIR):
    """Read published results and verify selection provenance."""
    directory = Path(directory)
    manifest_path = directory / "manifest.json"

    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Further evaluation results are not available yet."
        )

    manifest = json.loads(manifest_path.read_text())

    if manifest.get("phase") != "further_evaluation":
        raise ValueError("Invalid evaluation phase.")

    if manifest.get("configuration_count") != 15:
        raise ValueError("Expected 15 evaluated configurations.")

    if not selection_hash_matches(SELECTION_PATH, manifest.get("selection_sha256")):
        raise ValueError("Evaluation selection hash mismatch.")

    if (
        manifest.get("hyperparameter_tuning") is not False
        or manifest.get("train_only_preprocessing") is not True
    ):
        raise ValueError("Invalid evaluation settings.")

    planned = manifest.get("planned_fits", 0)

    if planned <= 0 or planned != manifest.get("completed_fits"):
        raise ValueError("Incomplete further evaluation.")

    tables = {}

    for name in [
        "pooled_summary",
        "yearly_metrics",
        "monthly_metrics",
        "baseline_summary",
        "baseline_comparison",
    ]:
        tables[name] = pd.read_csv(
            directory / f"{name}.csv",
            dtype={"candidate_id": str},
        )

    pooled = tables["pooled_summary"]
    selected = read_approved_configurations()

    keys = [
        "candidate_id",
        "model",
        "horizon_days",
        "feature_set",
        "window_type",
    ]

    expected = set(
        selected[keys].itertuples(index=False, name=None)
    )

    actual = set(
        pooled[keys].itertuples(index=False, name=None)
    )

    if len(pooled) != 15 or actual != expected:
        raise ValueError("Evaluation configuration mismatch.")

    if len(tables["monthly_metrics"]) != planned:
        raise ValueError("Incomplete monthly evaluation metrics.")

    return manifest, tables


def read_combined_tuning():
    """Read published combined tuning CSV tables."""
    selected = read_approved_configurations()

    tables = {
        "selected_configurations": selected,
    }

    for path in sorted(COMBINED_DIR.glob("*.csv")):
        if path.name != "selected_configurations.csv":
            tables[path.stem] = pd.read_csv(path)

    return tables
