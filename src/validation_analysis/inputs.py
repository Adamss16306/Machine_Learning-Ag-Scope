"""Provisional input adapter and checks for out-of-sample validation rows."""

from dataclasses import dataclass
from itertools import product
from numbers import Integral

import numpy as np
import pandas as pd


START = pd.Timestamp("2021-01-01", tz="UTC")
END = pd.Timestamp("2024-01-01", tz="UTC")
MONTHS = tuple(pd.date_range(START, END, freq="MS", inclusive="left").strftime("%Y-%m"))
WINDOWS = ("rolling", "expanding")
PAIR = ["model", "horizon_days"]
CONFIG = ["feature_set", "window_type", *PAIR]
BASE = ["baseline", "window_type", "horizon_days"]
OBSERVATION = ["horizon_days", "decision_time", "target_time", "y_true"]


@dataclass(frozen=True)
class Plan:
    """Expected dimensions, specified independently of the observed results."""

    feature_sets: tuple[str, ...] = (
        "compact", "compact_plus_return133", "backward_without_volume_relative_31",
    )
    models: tuple[str, ...] = (
        "naive_bayes", "decision_tree", "random_forest", "svm", "xgboost",
    )
    horizons: tuple[int, ...] = (1, 7, 30)
    baselines: tuple[str, ...] = ("always_up",)
    # Only declare an empty block after confirming it against the split calendar.
    empty_blocks: tuple[tuple[int, str], ...] = ()

    def __post_init__(self):
        for labels in (self.feature_sets, self.models, self.baselines):
            if not labels or len(set(labels)) != len(labels) or any(
                not isinstance(v, str) or not v.strip() for v in labels
            ):
                raise ValueError("Expected nonempty, distinct names")
        if not self.horizons or len(set(self.horizons)) != len(self.horizons) or any(
            isinstance(h, bool) or not isinstance(h, Integral) or h <= 0 for h in self.horizons
        ):
            raise ValueError("Expected distinct positive calendar horizons")
        for horizon, month in self.empty_blocks:
            if horizon not in self.horizons or month != MONTHS[-1]:
                raise ValueError("Only an explicit end-of-validation block can be empty")


def read_csv(path, *, columns=None, constants=None, **options):
    """Map one explicit file to internal fields. Never overwrite observed metadata."""
    frame = pd.read_csv(path, **options).rename(columns=columns or {}, errors="raise")
    if not frame.columns.is_unique:
        raise ValueError("Column mapping creates duplicate fields")
    for key, value in (constants or {}).items():
        if key in frame and (frame[key].isna().any() or not frame[key].eq(value).all()):
            raise ValueError(f"Conflicting metadata for {key}")
        frame[key] = value
    return frame


def _normalize(frame, keys, plan):
    required = list(dict.fromkeys([*keys, *OBSERVATION]))
    if keys:
        required.extend(["y_pred", "score"])
    if not frame.columns.is_unique:
        raise ValueError("Duplicate input columns")
    missing = set(required).difference(frame.columns)
    if missing:
        raise ValueError(f"Missing fields: {sorted(missing)}")
    if frame.empty or frame[required].isna().any().any():
        raise ValueError("Empty input or missing required values")
    data = frame[required].copy()
    for name in ("decision_time", "target_time"):
        data[name] = pd.to_datetime(data[name], utc=True, errors="raise", format="mixed")
    times = data.decision_time
    if not times.between(START, END, inclusive="left").all() or not data.target_time.lt(END).all():
        raise ValueError("Decision and target must be inside the 2021-2023 validation period")
    if not pd.api.types.is_integer_dtype(data.horizon_days) or not data.horizon_days.isin(
        plan.horizons
    ).all():
        raise ValueError("Unexpected horizon_days")
    data["horizon_days"] = data.horizon_days.astype("int64")
    if not data.target_time.ge(times + pd.to_timedelta(data.horizon_days, unit="D")).all():
        raise ValueError("Target precedes the requested calendar horizon")
    for name in ("y_true", "y_pred") if keys else ("y_true",):
        if not data[name].isin([0, 1]).all():
            raise ValueError(f"Expected binary {name}")
        data[name] = data[name].astype("int8")
    if keys:
        data["score"] = pd.to_numeric(data.score, errors="raise")
        if not np.isfinite(data.score).all():
            raise ValueError("Non-finite prediction score")
        if "score_type" in frame:
            if frame.score_type.isna().any() or (
                frame.groupby(keys, observed=True).score_type.nunique() != 1
            ).any():
                raise ValueError("Inconsistent score_type within a pooled series")
    if keys == BASE:
        up = data.loc[data.baseline == "always_up"]
        if not up.y_pred.eq(1).all() or up.score.nunique() > 1:
            raise ValueError("Invalid always_up baseline")
    start = times.dt.normalize() - pd.to_timedelta(times.dt.day - 1, unit="D")
    if "test_start" in frame or "test_end" in frame:
        for name, expected in (("test_start", start), ("test_end", start + pd.offsets.MonthBegin())):
            if name not in frame or not pd.to_datetime(
                frame[name], utc=True, format="mixed"
            ).eq(expected).all():
                raise ValueError(f"Incorrect monthly boundary: {name}")
    if "block_id" in frame:
        # Allow either zero- or one-based block indices, but never mixed calendars.
        ids = pd.to_numeric(frame.block_id, errors="raise")
        offset = ids - ((times.dt.year - START.year) * 12 + times.dt.month - 1)
        if offset.isna().any() or offset.nunique() != 1 or offset.iloc[0] not in (0, 1):
            raise ValueError("Inconsistent monthly block_id")
    return data


def _check_groups(data, keys, expected, calendar):
    if data.duplicated([*keys, "decision_time"]).any():
        raise ValueError(f"Duplicate decision in {keys}")
    if set(data[keys].drop_duplicates().itertuples(index=False, name=None)) != expected:
        raise ValueError(f"Incomplete or unexpected grid for {keys}")
    for key, group in data.groupby(keys, sort=False, observed=True):
        rows = group[OBSERVATION].sort_values("decision_time").reset_index(drop=True)
        reference = calendar[key[-1]]
        if len(rows) != len(reference) or not rows.eq(reference).all().all():
            raise ValueError(f"Unmatched decision, target or label for {key}")


def validated_rows(predictions, baselines, plan, expected_rows=None):
    """Match every run against one common calendar per horizon, independent of row order."""
    models = _normalize(predictions, CONFIG, plan)
    base = _normalize(baselines, BASE, plan)
    if expected_rows is None:
        reference = base.loc[
            (base.baseline == plan.baselines[0]) & (base.window_type == WINDOWS[0]),
            OBSERVATION,
        ]
    else:
        reference = _normalize(expected_rows, [], plan)
    if reference.duplicated(["horizon_days", "decision_time"]).any():
        raise ValueError("Duplicate decision in reference calendar")
    actual = set(zip(reference.horizon_days, reference.decision_time.dt.strftime("%Y-%m")))
    expected = set(product(plan.horizons, MONTHS)).difference(plan.empty_blocks)
    if actual != expected:
        raise ValueError(f"Unexpected validation month coverage: {sorted(actual ^ expected)}")
    calendar = {
        horizon: rows.sort_values("decision_time").reset_index(drop=True)
        for horizon, rows in reference.groupby("horizon_days")
    }
    _check_groups(base, BASE, set(product(plan.baselines, WINDOWS, plan.horizons)), calendar)
    grid = set(product(plan.feature_sets, WINDOWS, plan.models, plan.horizons))
    _check_groups(models, CONFIG, grid, calendar)
    return models, base


def coverage(base, plan):
    """Count distinct verified decisions once, irrespective of the number of runs."""
    sample = base.loc[
        (base.baseline == plan.baselines[0]) & (base.window_type == WINDOWS[0])
    ]
    grid = pd.MultiIndex.from_product([plan.horizons, MONTHS], names=["horizon_days", "month"])
    groups = sample.groupby(["horizon_days", sample.decision_time.dt.strftime("%Y-%m")])
    counts = groups.y_true.agg(n_rows="size", n_up="sum").reindex(grid, fill_value=0)
    counts["empty_block"] = counts.n_rows.eq(0)
    counts["single_class"] = ~counts.empty_block & (
        counts.n_up.eq(0) | counts.n_up.eq(counts.n_rows)
    )
    return counts.reset_index()
