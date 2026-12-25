"""Check eligible evaluation blocks and build a split calendar."""

import pandas as pd

from src.part_b.data_splitter import horizon_frame


def build_schedule(config, data, blocks):

    phase = config.get("active_phase", "screening")

    cutoff = pd.Timestamp(
        config["experiments"][phase]["end_date"],
        tz="UTC",
    )

    schedule = {}
    skipped = []
    calendar = []

    for horizon in config["targets"]["horizons"]:

        frame = horizon_frame(data, horizon)
        schedule[horizon] = []

        for block_id, (start, end) in enumerate(blocks, 1):

            test = frame.loc[
                (frame["decision_time"] >= start)
                & (frame["decision_time"] < end)
            ]

            if test.empty:

                # Only the confirmed final validation block may be empty.
                allowed = (
                    phase == "validation"
                    and horizon == 30
                    and start == pd.Timestamp(
                        "2023-12-01", tz="UTC"
                    )
                    and end == cutoff
                )

                # A final block may have no possible outcome
                # when its horizon reaches the phase cutoff.
                if phase == "further_evaluation":
                    allowed = (
                            end == cutoff
                            and start + pd.Timedelta(days=horizon)
                            >= cutoff
                    )

                if not allowed:
                    raise ValueError(
                        f"Unexpected empty block: "
                        f"{horizon}d | {start}"
                    )

                skipped.append({
                    "horizon_days": horizon,
                    "block_id": block_id,
                    "test_start": str(start),
                    "test_end": str(end),
                    "reason": "skipped_no_eligible_targets",
                })

                print(
                    f"Skipping {horizon}d block {block_id}: "
                    "no eligible targets."
                )

                continue

            # Outcomes must stay inside the active phase.
            if not test["target_time"].lt(cutoff).all():
                raise ValueError(
                    "Target crosses the phase cutoff."
                )

            schedule[horizon].append(
                (block_id, start, end)
            )

            rows = test[
                ["decision_time", "target_time", "y"]
            ].copy()

            rows = rows.rename(columns={"y": "y_true"})
            rows["horizon_days"] = horizon

            calendar.append(rows)

    if not calendar:
        raise ValueError("No eligible evaluation rows.")

    calendar = pd.concat(
        calendar,
        ignore_index=True,
    )

    if calendar.duplicated(
        ["horizon_days", "decision_time"]
    ).any():
        raise ValueError("Duplicate calendar observations.")

    return schedule, skipped, calendar