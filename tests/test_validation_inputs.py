"""Check calendar integrity and the provisional CSV boundary."""

import numpy as np
import pandas as pd
import pytest

from src.validation_analysis import Plan, analyze, read_csv
from src.validation_analysis.inputs import validated_rows


PLAN = Plan(feature_sets=("compact",), models=("svm",), horizons=(1,))


@pytest.fixture
def batch():
    dates = pd.date_range("2021-01-01", periods=36, freq="MS", tz="UTC")
    rows = pd.DataFrame({
        "decision_time": dates, "target_time": dates + pd.Timedelta(days=1),
        "horizon_days": 1, "y_true": [0, 1] * 18,
        "test_start": dates, "test_end": dates + pd.offsets.MonthBegin(),
        "block_id": range(1, 37),
    })
    both = pd.concat(
        [rows.assign(window_type=window, y_pred=1, score=1.0)
         for window in ("rolling", "expanding")], ignore_index=True
    )
    return (both.assign(feature_set="compact", model="svm"),
            both.assign(baseline="always_up"), rows)


@pytest.mark.parametrize(("field", "value", "reason"), [
    ("feature_set", "unexpected", "grid"),
    ("model", "unexpected", "grid"),
    ("window_type", "sliding", "grid"),
    ("horizon_days", 7, "horizon"),
    ("y_true", 1, "Unmatched"),
    ("y_pred", 2, "binary"),
    ("score", np.inf, "Non-finite"),
    ("score", np.nan, "missing"),
    ("block_id", 2, "block_id"),
    ("decision_time", pd.Timestamp("2020-12-31", tz="UTC"), "period"),
    ("target_time", pd.Timestamp("2024-01-01", tz="UTC"), "period"),
    ("target_time", pd.Timestamp("2021-01-01 23:00", tz="UTC"), "horizon"),
    ("target_time", pd.Timestamp("2021-01-03", tz="UTC"), "Unmatched"),
    ("test_end", pd.Timestamp("2021-02-02", tz="UTC"), "boundary"),
])
def test_bad_cells_fail_before_ranking(batch, field, value, reason):
    p, b, _ = batch
    p.loc[0, field] = value
    with pytest.raises(ValueError, match=reason):
        analyze(p, b, plan=PLAN)


def test_equal_counts_do_not_prove_alignment(batch):
    p, b, _ = batch
    p.loc[0, ["decision_time", "target_time"]] += pd.Timedelta(hours=4)
    with pytest.raises(ValueError, match="Unmatched"):
        validated_rows(p, b, PLAN)


def test_missing_or_duplicate_predictions_and_missing_windows(batch):
    p, b, _ = batch
    for partial in (p.iloc[1:], p.iloc[:36], pd.concat([p, p.iloc[:1]])):
        with pytest.raises(ValueError, match="Unmatched|grid|Duplicate"):
            validated_rows(partial, b, PLAN)
    with pytest.raises(ValueError, match="grid"):
        validated_rows(p, b.iloc[:36], PLAN)
    with pytest.raises(ValueError, match="Missing fields"):
        validated_rows(p.drop(columns="score"), b, PLAN)


def test_missing_month_in_every_run_is_rejected(batch):
    p, b, _ = batch
    with pytest.raises(ValueError, match="month coverage"):
        validated_rows(p[p.block_id != 8], b[b.block_id != 8], PLAN)


def test_independent_calendar_detects_common_omission_with_all_months_present(batch):
    p, b, calendar = batch
    extra = calendar.iloc[[0]].copy()
    extra["decision_time"] += pd.Timedelta(hours=4)
    extra["target_time"] += pd.Timedelta(hours=4)
    with pytest.raises(ValueError, match="Unmatched"):
        validated_rows(p, b, PLAN, pd.concat([calendar, extra], ignore_index=True))


def test_no_out_of_period_targets_even_for_declared_empty_block(batch):
    p, b, _ = batch
    plan = Plan(feature_sets=("compact",), models=("svm",), horizons=(30,),
                empty_blocks=((30, "2023-12"),))
    for t in (p, b):
        t["horizon_days"] = 30
        t["target_time"] = t.decision_time + pd.Timedelta(days=30)
    with pytest.raises(ValueError, match="month coverage"):
        validated_rows(p, b, plan)
    tables = analyze(p[p.block_id < 36], b[b.block_id < 36], plan=plan)
    counts = tables["monthly_coverage"]
    assert counts.empty_block.sum() == 1 and counts.single_class.sum() == 35
    assert counts.iloc[-1].month == "2023-12"
    assert counts.iloc[-1].n_rows == 0
    assert tables["configurations"].roc_auc.eq(0.5).all()
    p.loc[p.block_id == 36, "target_time"] = pd.Timestamp("2024-01-02", tz="UTC")
    with pytest.raises(ValueError, match="period"):
        validated_rows(p, b, plan)


def test_invalid_baseline_is_rejected(batch):
    p, b, _ = batch
    b.loc[0, "y_pred"] = 0
    with pytest.raises(ValueError, match="always_up"):
        validated_rows(p, b, PLAN)


def test_mixed_score_types_cannot_be_pooled(batch):
    p, b, _ = batch
    p["score_type"] = "decision_function"
    p.loc[0, "score_type"] = "probability"
    with pytest.raises(ValueError, match="score_type"):
        validated_rows(p, b, PLAN)


def test_adapt_csvs_without_coupling_runner_names_or_overwriting_values(tmp_path, batch):
    p, b, _ = batch
    path = tmp_path / "arbitrary-name.csv"
    p.drop(columns="model").rename(columns={"score": "margin"}).to_csv(path, index=False)
    mapped = read_csv(path, columns={"margin": "score"}, constants={"model": "svm"})
    validated_rows(mapped, b, PLAN)
    with pytest.raises(ValueError, match="Conflicting"):
        read_csv(path, constants={"window_type": "expanding"})
    with pytest.raises(ValueError, match="duplicate"):
        read_csv(path, columns={"margin": "y_true"})


def test_invalid_plan_or_shortlist_size(batch):
    p, b, _ = batch
    with pytest.raises(ValueError, match="top_k"):
        analyze(p, b, plan=PLAN, top_k=0)
    with pytest.raises(ValueError, match="distinct"):
        Plan(models=("svm", "svm"))
    with pytest.raises(ValueError, match="empty"):
        Plan(empty_blocks=((1, "2022-04"),))
