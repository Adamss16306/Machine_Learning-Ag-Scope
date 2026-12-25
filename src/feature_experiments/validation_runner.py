"""Run feature set experiments on the validation period."""

import argparse
from copy import deepcopy

from src.feature_experiments.runner import (
    ROOT,
    load_config,
    run_baseline,
)

from src.feature_experiments.feature_set_runner import (
    run_feature_set,
)


FEATURE_SETS = (
    "compact",
    "compact_plus_return133",
    "backward_without_volume_relative_31",
)

WINDOW_TYPES = (
    "rolling",
    "expanding",
)


def validation_config(window_type):
    """Create an isolated configuration for validation."""

    if window_type not in WINDOW_TYPES:
        raise ValueError("Invalid window type.")

    config = deepcopy(load_config())

    # Keep the original training history.
    config["active_phase"] = "validation"

    config["splitting"]["window_types"] = [window_type]

    config["training"]["hyperparameter_tuning"] = False

    # Store validation results separately from screening.
    config["results"]["path"] = (
        "results/summary/feature_experiments/"
        f"validation/{window_type}"
    )

    return config


def run_validation(window_type, feature_set=None, baseline=False):
    """Run a validation baseline or a selected feature set."""

    config = validation_config(window_type)

    output_dir = ROOT / config["results"]["path"]
    baseline_path = output_dir / "baseline_predictions.csv"

    if baseline == (feature_set is not None):
        raise ValueError(
            "Choose either baseline or one feature set."
        )

    if baseline:
        if baseline_path.exists():
            raise FileExistsError(
                f"Baseline already exists: {baseline_path}"
            )

        run_baseline(config=config)
        return

    if feature_set not in FEATURE_SETS:
        raise ValueError("Invalid validation feature set.")

    if not baseline_path.is_file():
        raise FileNotFoundError(
            "Run the validation baseline first."
        )

    run_feature_set(
        feature_set,
        config=config,
    )


def main():

    parser = argparse.ArgumentParser(
        description="Run feature set validation."
    )

    parser.add_argument(
        "--window-type",
        required=True,
        choices=WINDOW_TYPES,
    )

    group = parser.add_mutually_exclusive_group(
        required=True
    )

    group.add_argument(
        "--baseline",
        action="store_true",
    )

    group.add_argument(
        "--feature-set",
        choices=FEATURE_SETS,
    )

    args = parser.parse_args()

    run_validation(
        window_type=args.window_type,
        feature_set=args.feature_set,
        baseline=args.baseline,
    )


if __name__ == "__main__":
    main()