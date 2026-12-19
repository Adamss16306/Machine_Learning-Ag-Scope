import numpy as np
import pandas as pd
from dashboard import END_TEST, FINAL_TEST, FIRST_TEST, ROLL_MONTHS, START

def purged_positions(frame, train_candidates, test_positions, test_start):
    train_candidates = np.asarray(train_candidates, dtype=int)
    test_positions = np.asarray(test_positions, dtype=int)
    if not len(test_positions):
        raise ValueError(f"Empty validation or test period starting {test_start}")
    candidates = frame.iloc[train_candidates]
    keep = candidates["target_time"].lt(test_start).to_numpy()
    train = train_candidates[keep]
    assert frame.iloc[test_positions]["timestamp"].ge(test_start).all()
    assert frame.iloc[train]["timestamp"].lt(test_start).all()
    assert frame.iloc[train]["target_time"].lt(test_start).all()
    if frame.iloc[train]["y"].nunique() != 2:
        raise ValueError(f"Purged training split at {test_start} needs both classes")
    return train, test_positions, int((~keep).sum())

def expanding_cv(frame, n_splits):
    """Yield expanding splits on sorted rows, purged using label-end timestamps."""
    for validation in np.array_split(np.arange(len(frame)), n_splits + 1)[1:]:
        if not len(validation):
            raise ValueError("Too few labeled observations for expanding CV")
        boundary = frame.iloc[validation[0]]["timestamp"]
        train, valid, _ = purged_positions(
            frame, np.arange(validation[0]), validation, boundary
        )
        yield train, valid

def inner_holdout(frame):
    """Use the last quarter of the available training rows as validation."""
    split = int(0.75 * len(frame))
    if not 0 < split < len(frame):
        raise ValueError("Too few observations for inner validation")
    boundary = frame.iloc[split]["timestamp"]
    train, valid, _ = purged_positions(
        frame, np.arange(split), np.arange(split, len(frame)), boundary
    )
    return [(train, valid)]

def course_split(frame):
    split = int(0.70 * len(frame))
    if not 0 < split < len(frame):
        raise ValueError("Too few labeled observations for a chronological 70/30 split.")
    boundary = frame.iloc[split]["timestamp"]
    train, test, removed = purged_positions(
        frame, np.arange(split), np.arange(split, len(frame)), boundary
    )
    return frame.iloc[train].reset_index(drop=True), frame.iloc[test].copy(), removed

def schedule():
    starts = list(pd.date_range(FIRST_TEST, FINAL_TEST, freq="MS", inclusive="left"))
    blocks = [(start, start + pd.offsets.MonthBegin(1)) for start in starts]
    blocks.append((FINAL_TEST, END_TEST))
    assert len(blocks) == 130
    return blocks

def plan(frame, horizon, window):
    for fold, (start, end) in enumerate(schedule(), 1):
        lower = START if window == "expanding" else max(
            START, start - pd.DateOffset(months=ROLL_MONTHS)
        )
        ts = frame["timestamp"]
        train_candidates = np.flatnonzero(ts.ge(lower) & ts.lt(start))
        test_candidates = np.flatnonzero(ts.ge(start) & ts.lt(end))
        tr, te, removed = purged_positions(frame, train_candidates, test_candidates, start)
        train = frame.iloc[tr].reset_index(drop=True)
        test = frame.iloc[te].copy()
        row = {
            "fold": fold, "horizon": horizon, "window": window,
            "calendar_train_start": lower, "train_start": train["timestamp"].min(),
            "train_end": train["timestamp"].max(),
            "max_train_target_time": train["target_time"].max(),
            "test_start": start, "test_end_exclusive": end,
            "first_test_timestamp": test["timestamp"].min(),
            "last_test_timestamp": test["timestamp"].max(),
            "n_train": len(train), "n_test": len(test), "purged_rows": removed,
            "n_test_october": int(test["timestamp"].dt.month.eq(10).sum()) if fold == 130 else None,
            "n_test_november": int(test["timestamp"].dt.month.eq(11).sum()) if fold == 130 else None,
        }
        yield train, test, row
