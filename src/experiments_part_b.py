from pathlib import Path

import pandas as pd
import yaml

from src.experiments import _read_features
from src.part_b.data_splitter import (
    horizon_frame,
    walk_forward_blocks,
    walk_forward_split,
)
from src.part_b.training import train_and_checkpoint
from src.evaluation import (
    model_predictions,
    evaluate_predictions,
    baseline_predictions,
)


def run_part_b():
    with open("configs/part_b.yaml", "r") as file:
        config = yaml.safe_load(file)

    settings = config["part_b"]
    horizons = config["targets"]["horizons"]
    models = config["models"]

    output_dir = Path(settings["results_path"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data = _read_features(
        config["data"]["features_path"],
        horizons,
    )

    blocks = walk_forward_blocks(
        first_test_date=settings["first_test_date"],
        end_test_date=settings["end_test_date"],
        final_test_start=settings["final_test_start"],
        test_months=settings["test_months"],
        step_months=settings["step_months"],
    )

    all_metrics = []
    all_predictions = []

    total = (
        len(blocks)
        * len(horizons)
        * len(settings["window_types"])
        * len(models)
    )

    completed = 0

    for horizon in horizons:
        frame = horizon_frame(data, horizon)

        for block_id, (test_start, test_end) in enumerate(
            blocks, start=1
        ):
            for window_type in settings["window_types"]:

                train, test, info = walk_forward_split(
                    frame,
                    test_start=test_start,
                    test_end=test_end,
                    window_type=window_type,
                    start_date=settings["start_date"],
                    rolling_months=settings["rolling_months"],
                )

                block_predictions = []

                for model_name in models:

                    completed += 1

                    print(
                        f"\n[{completed}/{total}] "
                        f"{window_type} | {horizon}d | "
                        f"{test_start.date()} | {model_name}"
                    )

                    bundle, checkpoint, resumed = (
                        train_and_checkpoint(
                            model_name,
                            train,
                            horizon,
                            output_dir / "checkpoints",
                            random_state=config[
                                "project"
                            ]["random_state"],
                            n_jobs=settings["n_jobs"],
                            validation_fraction=settings[
                                "inner_validation_fraction"
                            ],
                            verbose=0,
                        )
                    )

                    predictions = model_predictions(
                        bundle, test
                    )

                    block_predictions.append(predictions)

                baselines = baseline_predictions(
                    train, test, data, horizon
                )

                block_predictions.append(baselines)

                predictions = pd.concat(
                    block_predictions,
                    ignore_index=True,
                )

                predictions["block_id"] = block_id
                predictions["window_type"] = window_type
                predictions["test_start"] = test_start
                predictions["test_end"] = test_end

                all_predictions.append(predictions)

                for model_name, group in predictions.groupby(
                    "model", sort=False
                ):
                    metrics = evaluate_predictions(group)

                    all_metrics.append({
                        "model": model_name,
                        "horizon_days": horizon,
                        "block_id": block_id,
                        **info,
                        **metrics,
                    })

                # Save progress after each completed window.
                pd.DataFrame(all_metrics).to_csv(
                    output_dir / "walk_forward_metrics.csv",
                    index=False,
                )

                pd.concat(
                    all_predictions,
                    ignore_index=True,
                ).to_csv(
                    output_dir / "walk_forward_predictions.csv",
                    index=False,
                )

    print("\n===== Part B Completed =====")
    print("Model evaluations:", completed)
    print("Results saved to:", output_dir)


if __name__ == "__main__":
    run_part_b()