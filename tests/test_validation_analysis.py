"""Synthetic validation predictions only. No training or market data required."""

from itertools import product

import numpy as np
import pandas as pd
import pytest

from src.evaluation import evaluate_predictions
from src.validation_analysis import Plan, analyze, read_csv
from src.validation_analysis.inputs import WINDOWS


SMALL = Plan(feature_sets=("a", "b"), models=("tree",), horizons=(1,))


def inputs(plan=SMALL):
    models, signals, calendars = [], [], []
    starts = pd.date_range("2021-01-01", periods=36, freq="MS", tz="UTC")
    for horizon in plan.horizons:
        times = starts.repeat(2) + pd.to_timedelta([0, 4] * len(starts), unit="h")
        calendar = pd.DataFrame({
            "horizon_days": horizon,
            "decision_time": times,
            "target_time": times + pd.Timedelta(days=horizon),
            "y_true": [0, 1] * len(starts),
            "test_start": starts.repeat(2),
            "test_end": (starts + pd.offsets.MonthBegin()).repeat(2),
            "block_id": np.arange(1, len(starts) + 1).repeat(2),
        })
        calendars.append(calendar)
        for window in WINDOWS:
            for name in plan.baselines:
                prediction = 1 if name == "always_up" or window == "rolling" else 0
                signals.append(calendar.assign(
                    window_type=window, baseline=name, y_pred=prediction, score=prediction,
                ))
            for feature, model in product(plan.feature_sets, plan.models):
                models.append(calendar.assign(
                    feature_set=feature, model=model, window_type=window,
                    y_pred=calendar.y_true, score=calendar.y_true.astype(float),
                ))
    return tuple(pd.concat(parts, ignore_index=True) for parts in (models, signals, calendars))


def test_all_candidates_models_horizons_and_windows_match_after_shuffle():
    plan = Plan()
    predictions, baselines, reference = inputs(plan)
    reports = analyze(
        predictions.sample(frac=1, random_state=42), baselines, expected_rows=reference, top_k=1
    )
    assert len(reports["overall"]) == 6
    assert len(reports["monthly_coverage"]) == 108
    assert reports["monthly_coverage"].n_rows.eq(2).all()
    assert reports["monthly_coverage"].n_up.eq(1).all()
    assert len(reports["model_horizon"]) == 15
    assert len(reports["configurations"]) == 90
    assert len(reports["window_comparison"]) == 45
    assert len(reports["yearly"]) == len(reports["yearly_vs_baselines"]) == 270
    assert len(reports["yearly_overall"]) == 18
    assert len(reports["by_model"]) == 5
    assert len(reports["by_horizon"]) == 3
    assert reports["overall"].cells.eq(15).all()
    assert reports["configurations"]["rank"].eq(1).all()
    assert len(reports["tuning_candidates"]) == 90  # Keep all exact ties.
    assert all("decision_time" not in tab for tab in reports.values())


def test_ba_then_auc_dense_ranks_and_signed_window_deltas():
    p, b, _ = inputs()
    # a/rolling has perfect labels but reversed scores. BA still beats b/rolling.
    first = p.feature_set.eq("a") & p.window_type.eq("rolling")
    p.loc[first, "score"] = 1 - p.loc[first, "score"]
    p.loc[p.feature_set.eq("b"), "y_pred"] = 1
    reports = analyze(p, b, plan=SMALL, top_k=1)
    ranks = reports["configurations"].set_index(["feature_set", "window_type"])
    assert ranks.loc[("a", "expanding"), "rank"] == 1
    assert ranks.loc[("a", "rolling"), "rank"] == 2
    assert ranks.loc["b", "rank"].eq(3).all()
    assert reports["overall"]["rank"].tolist() == [1, 2, 3, 3]
    assert reports["tuning_candidates"].window_type.tolist() == ["expanding"]
    windows = reports["window_comparison"].set_index("feature_set")
    assert windows.loc["a", "roc_auc_delta"] == 1
    assert windows.loc["a", "ba_change_pp"] == 0


def test_pooled_metrics_are_not_monthly_or_yearly_means():
    p, b, _ = inputs()
    # One year has twice the observations. The other two years are perfect.
    def duplicate_year(table):
        extra = table.loc[table.decision_time.dt.year == 2021].copy()
        extra["decision_time"] += pd.Timedelta(hours=8)
        extra["target_time"] += pd.Timedelta(hours=8)
        return pd.concat([table, extra], ignore_index=True)

    p, b = map(duplicate_year, (p, b))
    p.loc[p.decision_time.dt.year == 2021, ["score", "y_pred"]] = 1
    tables = analyze(p, b, plan=SMALL)
    cell = tables["configurations"].iloc[0]
    direct = evaluate_predictions(p.loc[p.feature_set.eq("a") & p.window_type.eq("rolling")])
    for name, value in direct.items():
        assert cell[name] == pytest.approx(value)
    assert cell.balanced_accuracy == pytest.approx(0.75)
    assert tables["stability"].iloc[0].yearly_ba_mean == pytest.approx(5 / 6)
    assert tables["stability"].iloc[0].yearly_ba_sd_pp == pytest.approx(np.std([50, 100, 100]))


def test_baselines_match_window_and_horizon_and_bias_direction():
    plan = Plan(feature_sets=("a",), models=("tree",), horizons=(1, 7),
                baselines=("always_up", "train_majority"))
    p, b, _ = inputs(plan)
    mask = b.baseline.eq("train_majority") & b.horizon_days.eq(7) & b.window_type.eq("rolling")
    b.loc[mask, "y_pred"] = b.loc[mask, "y_true"]
    b.loc[mask, "score"] = b.loc[mask, "y_true"]
    p.loc[p.window_type.eq("expanding"), ["y_pred", "score"]] = 0
    tables = analyze(p, b, plan=plan)
    comparisons = tables["vs_baselines"].set_index(["baseline", "window_type", "horizon_days"])
    assert len(comparisons) == 8
    assert comparisons.loc[("train_majority", "rolling", 7), "ba_gain_pp"] == 0
    assert comparisons.loc[("train_majority", "rolling", 1), "ba_gain_pp"] == 50
    down = comparisons.loc[("always_up", "expanding", 7)]
    assert (down.tn, down.fp, down.fn, down.tp) == (36, 0, 36, 0)
    assert down.up_bias_pp == -50 and down.baseline_up_bias_pp == 50
    assert down.precision == down.recall == down.f1 == 0
    assert tables["window_comparison"].ba_change_pp.eq(-50).all()
    assert len(tables["configurations"]) == 4  # Multiple signals never reweight ranks.


def test_pair_ranks_reset_and_overall_weights_are_equal_across_horizons():
    plan = Plan(feature_sets=("a",), models=("tree", "svm"), horizons=(1, 7))
    p, b, _ = inputs(plan)
    p.loc[p.model.eq("svm") & p.horizon_days.eq(7), "y_pred"] = 1
    p.loc[p.model.eq("tree") & p.window_type.eq("rolling"), "y_pred"] = 0
    # Simulate different numbers of valid observations across horizons.
    p, b = [t.loc[t.horizon_days.eq(1) | t.y_true.eq(1) | t.block_id.le(6)] for t in (p, b)]
    tables = analyze(p, b, plan=plan, top_k=1)
    overall = tables["overall"].set_index("window_type")
    assert overall.loc["expanding", "balanced_accuracy"] == pytest.approx(0.875)
    assert overall.loc["rolling", "balanced_accuracy"] == pytest.approx(0.625)
    assert tables["tuning_candidates"].groupby(["model", "horizon_days"]).ngroups == 4
    assert tables["model_horizon"].iloc[0].model == "svm"
    assert tables["model_horizon"].iloc[0].horizon_days == 1
    assert tables["by_horizon"].iloc[0].horizon_days == 1


def test_single_class_year_stays_missing_but_pooled_recomputes():
    p, b, _ = inputs()
    for t in (p, b):
        t.loc[t.decision_time.dt.year == 2022, "y_true"] = 1
    tables = analyze(p, b, plan=SMALL)
    year = tables["yearly"].query("year == 2022")
    assert year[["balanced_accuracy", "roc_auc", "rank"]].isna().all().all()
    assert year.single_class.all() and year.accuracy.notna().all()
    assert tables["yearly_vs_baselines"].query("year == 2022").roc_auc_delta.isna().all()
    assert tables["stability"].defined_years.eq(2).all()
    assert tables["stability"].yearly_ba_sd_pp.isna().all()
    assert tables["configurations"].roc_auc.notna().all()


def test_single_class_horizon_never_gets_a_rank_or_a_substitute_auc():
    plan = Plan(feature_sets=("a",), models=("tree",), horizons=(1, 7))
    p, b, _ = inputs(plan)
    for t in (p, b):
        t.loc[t.horizon_days.eq(7), "y_true"] = 0
    tables = analyze(p, b, plan=plan)
    assert tables["overall"].defined_auc_cells.eq(1).all()
    assert tables["overall"][["roc_auc", "balanced_accuracy", "rank"]].isna().all().all()
    assert tables["tuning_candidates"].horizon_days.tolist() == [1, 1]
    assert tables["window_comparison"].query("horizon_days == 7").roc_auc_delta.isna().all()
    p["y_true"] = b["y_true"] = 0
    assert analyze(p, b, plan=plan)["tuning_candidates"].empty
