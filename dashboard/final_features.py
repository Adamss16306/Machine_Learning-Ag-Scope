"""Prepare dynamic features for final deployment inference."""

import numpy as np
import pandas as pd

from src.preprocessing import clean_data, validate_data
from src.feature_experiments.runner import load_config
from src.feature_experiments.features import build_feature
from src.feature_experiments.feature_set_runner import resolve_features


def prepare_final_features(bars, features, as_of=None):
    """Build ordered features using completed H4 candles only."""
    config = load_config()
    features = list(features)
    settings = resolve_features(config, features)

    data = bars.copy()

    if pd.api.types.is_numeric_dtype(data["timestamp"]):
        data["timestamp"] = pd.to_datetime(
            data["timestamp"], unit="ms", utc=True
        )
    else:
        data["timestamp"] = pd.to_datetime(
            data["timestamp"], utc=True
        )

    now = (
        pd.Timestamp.now(tz="UTC")
        if as_of is None
        else pd.to_datetime(as_of, utc=True)
    )

    duration = pd.Timedelta(hours=4)

    data = data.loc[
        data["timestamp"] + duration <= now
    ].copy()

    data = clean_data(data)
    validate_data(data)

    data = data.reset_index(drop=True)
    data["decision_time"] = data["timestamp"] + duration

    start = pd.to_datetime(
        config["splitting"]["start_date"], utc=True
    )

    warmup = max(
        item["warmup_bars"] for item in settings.values()
    )

    if len(data) <= warmup:
        raise ValueError(
            f"At least {warmup + 1} completed candles are required."
        )

    result = data.loc[
        data["decision_time"] >= start
    ].copy()

    for feature, details in settings.items():
        history = data.loc[
            data["decision_time"] < start
        ].tail(details["warmup_bars"])

        main = data.loc[
            data["decision_time"] >= start
        ]

        source = pd.concat([history, main])

        built = build_feature(
            source,
            details["feature_name"],
            details["period"],
        )

        values = built.set_index("decision_time")[feature]

        result[feature] = result["decision_time"].map(values)

        eligible = built.iloc[details["warmup_bars"]:]

        result = result.loc[
            result["decision_time"].isin(
                eligible["decision_time"]
            )
        ].copy()

    if result.empty:
        raise ValueError("No eligible inference rows.")

    if not np.isfinite(result[features].to_numpy()).all():
        raise ValueError("Non-finite final feature values.")

    base_columns = [
        column for column in result.columns
        if column not in features
    ]

    return result[base_columns + features].reset_index(drop=True)
