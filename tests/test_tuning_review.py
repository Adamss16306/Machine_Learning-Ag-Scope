"""Regression tests for the four approved development submissions."""

from collections import Counter
from decimal import Decimal

import pytest

from src.tuning_analysis import review
from src.tuning_analysis.registry import MODELS, read_rows, write_rows


def test_year_uses_pooled_counts_and_skips_only_undefined_auc():
    rows = [
        dict(tn="2", fp="0", fn="1", tp="1", roc_auc="0.8"),
        dict(tn="0", fp="6", fn="0", tp="0", roc_auc=""),
    ]
    ba, auc, defined, counts = review.annual_metrics(rows)
    assert ba == 0.375
    assert auc == 0.8 and defined == 1 and counts == (2, 6, 1, 1)
    assert review.annual_metrics(rows[1:])[:3] == (None, None, 0)


def test_reject_other_xgboost_source(tmp_path, monkeypatch):
    pins = read_rows(review.BASE / "approved_inputs.csv", ("path",))
    pins[-1]["path"] = pins[-1]["path"].replace("xgboost_verified", "osama")
    monkeypatch.setattr(review, "ROOT", tmp_path)
    monkeypatch.setattr(review, "BASE", tmp_path / "results/summary/hyperparameter_tuning")
    monkeypatch.setattr(review, "REGISTRY", tmp_path / "results/summary/feature_experiments/tuning/selected_candidates.csv")
    review.BASE.mkdir(parents=True, exist_ok=True)
    write_rows(review.BASE / "approved_inputs.csv", pins, list(pins[0]))
    with pytest.raises(ValueError, match="four six-file"):
        review.approved_folders()


def test_review_is_reproducible_and_not_a_final_export(tmp_path):
    tables = review.build()
    assert set(tables) == {"combined_tuning.csv", "yearly_performance.csv", "recommendations.csv"}
    for name, rows in tables.items():
        write_rows(tmp_path / name, rows, list(rows[0]))
        assert read_rows(tmp_path / name, ()) == read_rows(review.BASE / "combined" / name, ())
    combined = tables["combined_tuning.csv"]
    by_id = {r["candidate_id"]: r for r in combined}
    assert len(by_id) == 30
    assert Counter(r["model"] for r in combined) == {model: 6 for model in MODELS}
    years = tables["yearly_performance.csv"]
    assert len(years) == 90
    assert {r["year"] for r in years} == {2021, 2022, 2023}
    for cid, candidate in by_id.items():
        part = [r for r in years if r["candidate_id"] == cid]
        assert sum(r["folds"] for r in part) == int(candidate["n_cv_folds"])
        assert sum(r["defined_months"] for r in part) == candidate["tuned_auc_defined"]
        for variant, key in (("default", "default_cv_ba"), ("tuned", "best_cv_ba")):
            tn, fp, fn, tp = (sum(r[variant + "_" + c] for r in part) for c in ("tn", "fp", "fn", "tp"))
            assert ((tn / (tn + fp)) + (tp / (tp + fn))) / 2 == pytest.approx(float(candidate[key]))
    proposals = tables["recommendations.csv"]
    assert len(proposals) == len({review.pair(row) for row in proposals}) == 15
    assert all(r["approval"] == "pending" and "candidate_id" not in r for r in proposals)
    assert all(by_id[r["proposed_id"]]["pair_rank"] == 1 for r in proposals)
    assert all(r["review_flags"] for r in proposals if r["ba_margin_pp"] < Decimal("0.10"))
    tie, = [r for r in proposals if "exact tie" in r["review_flags"]]
    assert tie["proposed_id"] == "dt_30d_roll_backward"
    assert by_id[tie["alternative_id"]]["pair_rank"] == 1
