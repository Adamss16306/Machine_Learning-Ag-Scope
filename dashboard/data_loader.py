import os
import numpy as np
import pandas as pd
from dashboard import CLEAN, DATA_PATH, DATA_END, FEATURE_DATA, HORIZONS, OUT, START
from dashboard.feature_engineering import CATEGORICAL

def save_table(frame, path, preview=12):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)
    if preview:
        print(f"\n{path} ({len(frame):,} rows)", flush=True)
        print(frame.head(preview).to_string(index=False), flush=True)

COLUMNS = ["timestamp", "open", "high", "low", "close", "volume"]

PRICES = ["open", "high", "low", "close"]

def robust_outlier(values, threshold=8.0):
    median = values.median()
    mad = (values - median).abs().median()
    if pd.isna(mad) or mad == 0:
        return pd.Series(False, index=values.index)
    return (values - median).abs().gt(threshold * 1.4826 * mad)

def gap_crosses_weekend(previous, current):
    days = pd.date_range(previous.normalize(), current.normalize(), freq="D")
    return bool((days.day_of_week >= 5).any())

def clean_bars(source, diagnostics=False, *, end_exclusive=DATA_END):
    raw = pd.read_csv(source, usecols=COLUMNS)
    milliseconds = pd.to_numeric(raw["timestamp"], errors="coerce")
    excluded_early = milliseconds.lt(START.value // 10**6)
    excluded_late = milliseconds.ge(end_exclusive.value // 10**6)
    frame = raw.loc[~(excluded_early | excluded_late), COLUMNS].copy()
    frame["timestamp"] = pd.to_datetime(
        milliseconds.loc[frame.index], unit="ms", utc=True, errors="coerce"
    )
    missing = raw.loc[frame.index, COLUMNS].isna().sum()
    for column in COLUMNS[1:]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = frame[column].where(np.isfinite(frame[column]))

    bad_timestamp = frame["timestamp"].isna()
    observed_times = frame.loc[~bad_timestamp, "timestamp"]
    duplicate_timestamp_rows = observed_times.duplicated(keep=False).sum()
    originally_sorted = observed_times.is_monotonic_increasing
    backward_steps = observed_times.diff().lt(pd.Timedelta(0)).sum()

    nonpositive = frame[PRICES].le(0).any(axis=1)
    invalid_prices = frame[PRICES].isna().any(axis=1)
    ohlc_bad = (
        frame["high"].lt(frame[["open", "close", "low"]].max(axis=1))
        | frame["low"].gt(frame[["open", "close", "high"]].min(axis=1))
    )
    bad_volume = frame["volume"].lt(0)
    repaired = frame.copy()
    repaired.loc[bad_volume, "volume"] = np.nan
    usable = repaired.loc[~(bad_timestamp | nonpositive | invalid_prices | ohlc_bad)]
    usable = usable.sort_values("timestamp", kind="stable")
    exact_removed = len(usable) - len(usable.drop_duplicates())
    usable = usable.drop_duplicates()
    conflicts = usable["timestamp"].duplicated(keep=False)
    clean = usable.loc[~conflicts].reset_index(drop=True)
    if clean.empty:
        raise ValueError("No usable completed OHLCV bars in the selected date range.")

    if not diagnostics:
        return clean

    times = clean["timestamp"]
    durations = times.diff()
    is_4h = durations.eq(pd.Timedelta(hours=4))
    gap = clean.loc[durations.notna() & ~is_4h, ["timestamp"]].copy()
    gap["previous_timestamp"] = times.shift().loc[gap.index]
    gap["hours"] = durations.loc[gap.index].dt.total_seconds() / 3600
    gap["kind"] = [
        "Short interval" if row.hours < 4 else
        "Weekend-spanning gap" if gap_crosses_weekend(row.previous_timestamp, row.timestamp)
        else "Other long gap"
        for row in gap.itertuples()
    ]

    log_return = np.log(clean["close"]).diff()
    volume_log = np.log1p(clean["volume"])
    price_outlier = robust_outlier(np.log(clean["close"]))
    return_outlier = robust_outlier(log_return)
    volume_outlier = robust_outlier(volume_log)
    flags = clean[["timestamp", "close", "volume"]].assign(
        log_return=log_return, price_outlier=price_outlier,
        suspicious_jump=return_outlier, abnormal_volume=volume_outlier,
        zero_volume=clean["volume"].eq(0),
    )
    flag_columns = ["price_outlier", "suspicious_jump", "abnormal_volume", "zero_volume"]
    flags = flags.loc[flags[flag_columns].any(axis=1)]

    counts = {
        "raw_rows": len(raw),
        "excluded_pre_2015": excluded_early.sum(),
        "excluded_after_2026": excluded_late.sum(),
        "rows_after_date_filter_including_unparseable_timestamps": len(frame),
        "invalid_timestamp": bad_timestamp.sum(),
        "backward_steps_before_sort": backward_steps,
        "originally_sorted": int(originally_sorted),
        "duplicate_timestamp_rows_before_cleaning": duplicate_timestamp_rows,
        "unusable_price_rows": invalid_prices.sum(),
        "zero_or_negative_price_rows": nonpositive.sum(),
        "inconsistent_ohlc_rows": ohlc_bad.sum(),
        "negative_volume_cells_set_missing": bad_volume.sum(),
        "exact_duplicate_rows_removed": exact_removed,
        "conflicting_timestamp_rows_removed": conflicts.sum(),
        "clean_rows": len(clean),
        "exact_4h_intervals": is_4h.sum(),
        "other_intervals": len(gap),
        **{f"flag_{column}": int(flags[column].sum()) for column in flag_columns},
    }
    missing_table = pd.DataFrame({
        "column": COLUMNS,
        "raw_missing_after_date_filter": missing.reindex(COLUMNS).to_numpy(),
        "unusable_after_parse": frame[COLUMNS].isna().sum().to_numpy(),
        "missing_after_cleaning": clean[COLUMNS].isna().sum().to_numpy(),
    })
    return clean, pd.DataFrame(counts.items(), columns=["check", "count"]), missing_table, gap, flags

def read_clean():
    return pd.read_csv(CLEAN, parse_dates=["timestamp"])


def read_features():
    return pd.read_csv(
        FEATURE_DATA,
        dtype={column: str for column in CATEGORICAL},
        parse_dates=["timestamp", *[f"target_time_{h}" for h in HORIZONS]],
    )


def run_data_quality():
    clean, checks, missing, gaps, flags = clean_bars(DATA_PATH, diagnostics=True)
    save_table(clean, CLEAN)
    save_table(checks, OUT / "quality_checks.csv", preview=100)
    save_table(missing, OUT / "quality_missing.csv")
    save_table(gaps, OUT / "quality_irregular_intervals.csv")
    save_table(flags, OUT / "quality_flagged_observations.csv")

def load_data(file_path=DATA_PATH):
    """Compatibility with the original loader; returns cleaned bars and original ordering."""
    clean, checks, *_ = clean_bars(file_path, diagnostics=True)
    return clean, bool(checks.set_index("check").loc["originally_sorted", "count"])
