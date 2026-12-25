"""Read both validation trees without modifying the runner or its artifacts."""

import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import evaluate_predictions
from src.part_b.data_splitter import horizon_frame
from src.preprocessing import clean_data
from src.target_engineering import add_targets

from .analysis import COUNTS, METRICS, analyze
from .inputs import BASE, END, MONTHS, OBSERVATION, START, WINDOWS, Plan, read_csv


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results/summary/feature_experiments/validation"
CANDLES = ROOT / "data/raw/XAGUSD_H4.csv"

# Frozen feature order from the three screening finalists, independent of run metadata.
_COMPACT = [
    "rsi_31", "distance_sma_36", "volatility_133", "volume_relative_31",
    "candle_body_1", "simple_return_93",
]
_FORWARD = [*_COMPACT, "simple_return_133"]
FEATURES = {
    "compact": _COMPACT,
    "compact_plus_return133": _FORWARD,
    "backward_without_volume_relative_31": [
        f for f in _FORWARD if f != "volume_relative_31"
    ],
}


def split_calendar(candles):
    """Reconstruct the eligible test rows independently of all prediction files."""
    bars = pd.read_csv(candles)
    bars["timestamp"] = pd.to_datetime(bars["timestamp"], unit="ms", utc=True)
    if bars.timestamp.isna().any():
        raise ValueError("Missing H4 opening timestamp")
    closes = bars.timestamp + pd.Timedelta(hours=4)
    # Truncate before target lookup, even when a later candle exists in the raw file.
    bars = clean_data(bars.loc[closes.between(START, END, inclusive="left")])
    horizons = Plan().horizons
    labeled = add_targets(bars, horizons, bar_duration="4h")
    rows = []
    for horizon in horizons:
        frame = horizon_frame(labeled, horizon).rename(columns={"y": "y_true"})
        frame["horizon_days"] = horizon
        rows.append(frame[OBSERVATION])
    calendar = pd.concat(rows, ignore_index=True)
    observed = set(zip(calendar.horizon_days, calendar.decision_time.dt.strftime("%Y-%m")))
    missing = set(product(horizons, MONTHS)) - observed
    if missing - {(30, "2023-12")}:
        raise ValueError(f"Unexpected empty calendar blocks: {sorted(missing)}")
    # No report is produced until every manifest agrees with this calendar.
    return calendar, Plan(empty_blocks=tuple(sorted(missing)))


def _require(obj, **fields):
    for name, expected in fields.items():
        actual = obj.get(name)
        if type(actual) is not type(expected) or actual != expected:
            raise ValueError(f"Expected {name}={expected!r}, got {actual!r}")


def _check_manifest(path, window, feature_set, plan, expected_count):
    """Check the screening manifest layout plus validation-specific execution metadata."""
    try:
        meta = json.loads(path.read_text(encoding="utf-8-sig"))
        config = meta["config"]
        split = config["splitting"]
        training = config["training"]
        _require(config["project"], random_state=42)
        _require(config["data"], timeframe="H4", timestamp_unit="ms")
        _require(config["experiments"]["validation"],
                 start_date=str(START.date()), end_date=str(END.date()))
        _require(split, test_months=1, step_months=1, purge_overlapping_labels=True)
        _require(split, start_date="2015-01-01")
        if window == "rolling":
            _require(split, rolling_months=12)
        if "window_type" in meta:
            _require(meta, window_type=window)
            if "window_types" in split and window not in split["window_types"]:
                raise ValueError("Run window is absent from configured window_types")
        else:
            _require(split, window_types=[window])
        _require(training, hyperparameter_tuning=False)
        flags = [obj["train_only_preprocessing"] for obj in (training, meta)
                 if "train_only_preprocessing" in obj]
        if not flags or any(flag is not True for flag in flags):
            raise ValueError("Missing or invalid train_only_preprocessing declaration")
        if sorted(config["models"]) != sorted(plan.models):
            raise ValueError("Unexpected model list")
        if sorted(config["targets"]["horizons"]) != sorted(plan.horizons):
            raise ValueError("Unexpected horizon list")
        if sorted(config["baselines"]) != sorted(plan.baselines):
            raise ValueError("Unexpected baseline list")
        _require(config["evaluation"], primary_metric="balanced_accuracy")
        skipped = meta["skipped_blocks"]
        if not isinstance(skipped, list):
            raise ValueError("skipped_blocks must list the skipped horizon and month")
        blocks = []
        for item in skipped:
            month = item.get("month")
            if "test_start" in item:
                start = pd.to_datetime(item["test_start"], utc=True)
                if month is not None and month != start.strftime("%Y-%m"):
                    raise ValueError("Conflicting skipped month and test_start")
                month = start.strftime("%Y-%m")
                if start != pd.Timestamp(f"{month}-01", tz="UTC"):
                    raise ValueError("Incorrect skipped test_start")
            if "block_id" in item and item["block_id"] != MONTHS.index(month) + 1:
                raise ValueError("Incorrect skipped block_id")
            blocks.append((item["horizon_days"], month))
        if sorted(blocks) != sorted(plan.empty_blocks):
            raise ValueError("skipped_blocks disagree with the independent calendar")
        expected_fits = (len(MONTHS) * len(plan.horizons) - len(blocks)) * len(plan.models)
        _require(meta, feature_set=feature_set, features=FEATURES[feature_set],
                 feature_count=len(FEATURES[feature_set]), completed_fits=expected_fits,
                 prediction_count=expected_count)
    except (KeyError, TypeError, AttributeError, ValueError) as exc:
        raise ValueError(f"Invalid {path}: {exc}") from exc


def _read(path, window, *, feature_set=None):
    """Preserve raw file headers on disk and check the path against row metadata."""
    columns = {"model": "baseline"} if feature_set is None else {}
    try:
        frame = read_csv(path, columns=columns)
        if path.name.endswith("predictions.csv"):
            required = {"block_id", "test_start", "test_end", "score_type",
                        "y_pred", "score", *OBSERVATION}
            required.add("model" if feature_set is not None else "baseline")
            missing = required.difference(frame.columns)
            if missing:
                raise ValueError(f"Missing prediction columns: {sorted(missing)}")
        expected = {"window_type": window}
        if feature_set is not None:
            expected["feature_set"] = feature_set
        for key, value in expected.items():
            if frame.empty or frame[key].isna().any() or not frame[key].eq(value).all():
                raise ValueError(f"Conflicting {key} for {value}")
        return frame
    except (KeyError, ValueError) as exc:
        raise ValueError(f"Invalid {path}: {exc}") from exc


def _check_baseline_table(predictions, table, monthly):
    """Verify the runner's aggregate files while retaining raw scores for analysis."""
    keys = BASE + (["block_id"] if monthly else [])
    rows = []
    for key, group in predictions.groupby(keys, sort=False, observed=True):
        row = dict(zip(keys, key))
        row.update(evaluate_predictions(group))
        if monthly:
            for col in ("test_start", "test_end"):
                row[col] = pd.to_datetime(group[col].iloc[0], utc=True)
        if "prediction_up_rate" in table:
            row["prediction_up_rate"] = group.y_pred.mean()
        rows.append(row)
    expected = pd.DataFrame(rows).set_index(keys).sort_index()
    actual = table.set_index(keys).sort_index()
    if not actual.index.is_unique or not actual.index.equals(expected.index):
        raise ValueError("Missing, duplicate or unexpected baseline groups")
    for col in COUNTS + METRICS + (["prediction_up_rate"] if "prediction_up_rate" in table else []):
        if not np.allclose(actual[col].to_numpy(dtype=float), expected[col].to_numpy(dtype=float),
                           rtol=0, atol=1e-10, equal_nan=True):
            raise ValueError(f"Baseline {col} disagrees with raw predictions")
    if monthly:
        for col in ("test_start", "test_end"):
            if not pd.to_datetime(actual[col], utc=True).eq(expected[col]).all():
                raise ValueError(f"Incorrect baseline {col}")
        if "train_start" in actual:
            start = expected.test_start - pd.DateOffset(months=12)
            start = start.where(actual.index.get_level_values("window_type") == "rolling",
                                pd.Timestamp("2015-01-01", tz="UTC"))
            if not pd.to_datetime(actual.train_start, utc=True).eq(start).all():
                raise ValueError("Incorrect baseline train_start")


def runner_reports(root=RESULTS, candles=CANDLES, *, top_k=2):
    """Fail before ranking unless both windows pass all runner and calendar checks."""
    root = Path(root)
    sets = [(window, name, root / window / "feature_sets" / name)
            for window in WINDOWS for name in Plan().feature_sets]
    required = [folder / file for _, _, folder in sets
                for file in ("predictions.csv", "manifest.json")]
    required += [root / window / f"baseline_{kind}.csv" for window in WINDOWS
                 for kind in ("predictions", "metrics", "summary")]
    missing = [str(p.relative_to(root)) for p in required if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing runner files in {root}: " + ", ".join(missing))

    calendar, plan = split_calendar(candles)
    expected_count = len(calendar) * len(plan.models)
    for window, name, folder in sets:
        _check_manifest(folder / "manifest.json", window, name, plan, expected_count)

    baselines = []
    for window in WINDOWS:
        folder = root / window
        signal = _read(folder / "baseline_predictions.csv", window)
        for filename, monthly in (("baseline_metrics.csv", True), ("baseline_summary.csv", False)):
            path = folder / filename
            try:
                _check_baseline_table(signal, _read(path, window), monthly)
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f"Invalid {path}: {exc}") from exc
        baselines.append(signal)

    models = []
    for window, name, folder in sets:
        frame = _read(folder / "predictions.csv", window, feature_set=name)
        if len(frame) != expected_count:
            raise ValueError(f"Prediction count differs from calendar in {folder}")
        models.append(frame)
    return analyze(pd.concat(models, ignore_index=True), pd.concat(baselines, ignore_index=True),
                   expected_rows=calendar, plan=plan, top_k=top_k)
