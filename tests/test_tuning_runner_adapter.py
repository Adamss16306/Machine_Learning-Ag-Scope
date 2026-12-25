"""Regression checks against the completed two-model run, without retraining."""

import json
from math import isclose
from pathlib import Path
from shutil import copytree

import pytest

from src.tuning_analysis.analysis import _audit_folds, combine
from src.tuning_analysis.registry import read_rows, verify, write_rows
from src.tuning_analysis.runner import read_member, split_reference


SARA = Path(__file__).resolve().parents[1] / "results/summary/hyperparameter_tuning/sara"


@pytest.fixture(scope="module")
def reference():
    return split_reference()


@pytest.fixture(scope="module")
def registry():
    return {r["candidate_id"]: r for r in verify()}


def test_complete_member_with_matching_validation_defaults(registry, reference):
    summaries, folds = read_member(SARA, registry, reference)
    assert {s["candidate_id"] for s in summaries} == {
        cid for cid, r in registry.items() if r["model"] in {"naive_bayes", "decision_tree"}
    }
    protocols = {}
    for s in summaries:
        cid = s["candidate_id"]
        for metric in ("ba", "auc"):
            assert isclose(float(s[f"default_cv_{metric}"]), float(registry[cid][f"validation_{metric}"]),
                           rel_tol=0, abs_tol=1e-12)
        candidate_folds = {(r["variant"], r["fold_id"]): r for r in folds if r["candidate_id"] == cid}
        contract = _audit_folds(s, candidate_folds)
        assert protocols.setdefault(s["horizon_days"], contract) == contract
        if s["horizon_days"] == "30":
            assert s["n_cv_folds"] == "35" and s["tuned_auc_undefined"] == 9
        if s["best_params"] == "{}":
            assert s["ba_gain_pp"] == s["auc_gain_pp"] == 0


def test_member_alone_cannot_produce_combined_results():
    with pytest.raises(ValueError, match="Missing candidates"):
        combine([SARA])


@pytest.mark.parametrize("field,value", [
    ("status", "interrupted"), ("candidate_file_sha256", "wrong"),
    ("completed_fits", 1), ("undefined_auc_folds", 0), ("random_state", 0),
    ("selection", "mean_fold_ba"), ("parameter_grids", {}),
])
def test_reject_invalid_manifest(tmp_path, registry, reference, field, value):
    folder = copytree(SARA, tmp_path / "member")
    path = folder / "manifest.json"
    manifest = json.loads(path.read_text())
    manifest[field] = value
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="mismatch"):
        read_member(folder, registry, reference)


@pytest.mark.parametrize("table,field,value", [
    ("fold_scores", "drop", None), ("fold_scores", "duplicate", None),
    ("fold_scores", "tn", "200"), ("fold_scores", "single_class", "True"),
    ("fold_definitions", "train_rows", "1"), ("fold_definitions", "reason", "other"),
    ("fold_definitions", "last_train_target", "2021-01-01 00:00:00+00:00"),
    ("best_parameters", "model", "xgboost"), ("best_parameters", "best_cv_auc", "0.5"),
    ("tuning_results", "params", '{"x":1,"x":2}'), ("tuning_results", "parameter_rank", "999"),
    ("default_reference", "parameter_id", "1"),
])
def test_reject_inconsistent_tables(tmp_path, registry, reference, table, field, value):
    folder = copytree(SARA, tmp_path / "member")
    path = folder / f"{table}.csv"
    rows = read_rows(path, ())
    if field == "drop":
        rows.pop(0)
    elif field == "duplicate":
        rows.append(rows[0])
    elif field == "reason":
        next(r for r in rows if r["status"] == "skipped")[field] = value
    else:
        rows[0][field] = value
    path.unlink()
    write_rows(path, rows, list(rows[0]))
    with pytest.raises(ValueError):
        read_member(folder, registry, reference)
