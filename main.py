"""Run data-quality checks or prepare the feature and label dataset."""

import argparse
from pathlib import Path

import yaml

from src.data_loader import load_data
from src.preprocessing import (
    inspect_data,
    validate_data,
    clean_data,
)
from src.feature_engineering import build_features, FEATURES
from src.target_engineering import add_targets


# Resolve all configured paths from this directory.
ROOT = Path(__file__).resolve().parent


def load_config():
    config_path = ROOT / "configs" / "config.yaml"

    with config_path.open(encoding="utf-8") as file:
        return yaml.safe_load(file)


def project_path(relative_path):
    """Resolve a configured path inside the project directory."""
    relative = Path(relative_path)
    resolved = (ROOT / relative).resolve()

    if (
        relative.is_absolute()
        or not resolved.is_relative_to(ROOT)
    ):
        raise ValueError(
            "Configured paths must stay relative to the project root."
        )

    return resolved


def main():
    parser = argparse.ArgumentParser(
        description="Run an Ag-Scope preparation stage."
    )

    parser.add_argument(
        "stage",
        nargs="?",
        choices=["quality", "features", "part-a", "importance","export-models",],
        default="quality",
    )

    args = parser.parse_args()
    config = load_config()

    if args.stage == "export-models":
        from src.model_export import run_model_export

        run_model_export(
            config,
            project_path(config["data"]["features_path"]),
            project_path(config["part_a"]["results_path"]),
            project_path(
                config["feature_importance"]["results_path"]
            ),
            project_path(
                config["model_export"]["output_path"]
            ),
        )

        return

    if args.stage == "importance":
        from src.visualization import run_feature_importance

        run_feature_importance(
            config,
            project_path(config["data"]["features_path"]),
            project_path(config["part_a"]["results_path"]),
            project_path(
                config["feature_importance"]["results_path"]
            ),
        )

        return

    if args.stage == "part-a":
        from src.experiments import run_part_a

        run_part_a(
            config,
            project_path(config["data"]["features_path"]),
            project_path(config["part_a"]["results_path"]),
        )

        return

    # The existing loader expects H4 data with millisecond timestamps.
    if (
        config["data"]["timeframe"] != "H4"
        or config["data"]["timestamp_unit"] != "ms"
    ):
        raise ValueError(
            "This preparation pipeline expects H4 data with ms timestamps."
        )

    raw_path = project_path(config["data"]["path"])
    df, originally_sorted = load_data(raw_path)

    print("Data loaded successfully!")
    print("Originally sorted:", originally_sorted)

    # Reuse the project's existing quality checks.
    inspect_data(df)
    validate_data(df)
    clean = clean_data(df)

    if args.stage == "quality":
        print("\n===== Cleaned Data =====")
        print(clean.head())
        print("Final shape:", clean.shape)
        return

    # Generate features first, then add calendar labels.
    features = build_features(clean)

    result = add_targets(
        features,
        horizons=config["targets"]["horizons"],
    )

    output_path = project_path(
        config["data"]["features_path"]
    )

    # Keep the source dataset unchanged.
    if output_path == raw_path:
        raise ValueError(
            "The processed output must not overwrite the raw dataset."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Unknown labels remain empty in the CSV.
    result.to_csv(output_path, index=False)

    print("\n===== Features and Labels =====")
    print("Rows before features:", len(clean))
    print("Rows after warm-up:", len(result))
    print("Number of features:", len(FEATURES))
    print("Saved to:", output_path.relative_to(ROOT))

    labels = [
        f"label_{h}"
        for h in config["targets"]["horizons"]
    ]

    print("\nUnknown labels:")
    print(result[labels].isna().sum())


if __name__ == "__main__":
    main()