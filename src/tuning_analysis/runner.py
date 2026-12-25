"""Read and audit native shared tuning outputs, without fitting models."""

from collections import defaultdict
from functools import lru_cache
from hashlib import sha256
import json
from math import isclose

import pandas as pd
from sklearn.model_selection import ParameterGrid

from src.feature_experiments.feature_set_runner import load_feature_sets
from src.feature_experiments.runner import prepare_data
from src.feature_experiments.validation_runner import validation_config
from src.models import parameter_grid
from src.part_b.data_splitter import horizon_frame, walk_forward_split
from .analysis import FINAL, _params, _score
from .registry import IDENTITY, REGISTRY, read_rows

PROTOCOL = "fixed_pre2024_walk_forward"
COUNTS = ("n_rows", "n_up", "tn", "fp", "fn", "tp")
METRICS = (*COUNTS, "balanced_accuracy", "roc_auc")
OPTION = ("parameter_id", "is_default", "params", "parameter_rank", "n_cv_folds",
          "undefined_ba_folds", "undefined_auc_folds", *METRICS)


def _check(condition, context):
    if not condition:
        raise ValueError(f"Shared tuning output mismatch: {context}")


def _manifest(folder, registry):
    m = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    ids = m.get("candidate_ids", [])
    _check(ids and len(set(ids)) == len(ids) and set(ids) <= registry.keys(), "candidate IDs")
    models = sorted({registry[i]["model"] for i in ids})
    features = load_feature_sets()
    expected = {
        "status": "completed", "failed_candidates": [], "completed_candidates": len(ids),
        "random_state": 42, "protocol": PROTOCOL, "selection": "pooled_ba_then_pooled_auc",
        "cutoff": "2024-01-01T00:00:00+00:00", "models": models,
        "parameter_grids": {model: parameter_grid(model) for model in models},
        "feature_sets": {f: features[f]["features"] for f in {registry[i]["feature_set"] for i in ids}},
        # The runner records the rolling template even for mixed-window jobs.
        "config": validation_config("rolling"),
    }
    for key, value in expected.items():
        _check(m.get(key) == value, f"{folder.name} manifest {key}")
    raw = REGISTRY.read_bytes().replace(b"\r\n", b"\n")
    hashes = {sha256(raw.replace(b"\n", eol)).hexdigest() for eol in (b"\n", b"\r\n")}
    _check(m.get("candidate_file_sha256") in hashes, "registry checksum")
    return m


def _index(folder, name, fields, keys, candidates):
    grouped = defaultdict(dict)
    for row in read_rows(folder / f"{name}.csv", (*IDENTITY, *fields)):
        cid = row["candidate_id"]
        _check(cid in candidates and all(row[k] == candidates[cid][k] for k in IDENTITY),
               f"{name} metadata {cid}")
        key = tuple(row[k] for k in keys)
        _check(key not in grouped[cid], f"duplicate {name} {cid} {key}")
        grouped[cid][key] = row
    _check(grouped.keys() == candidates.keys(), f"{name} coverage")
    return grouped


def _rows_id(frame):
    rows = frame[["decision_time", "target_time", "y"]]
    return sha256(pd.util.hash_pandas_object(rows, index=False).values.tobytes()).hexdigest()


def split_reference():
    """Rebuild the expected purged calendar once per analysis, independent of outputs."""
    config = validation_config("rolling")
    data = prepare_data(config)
    dates = pd.date_range("2021-01-01", "2024-01-01", freq="MS", tz="UTC")

    @lru_cache(maxsize=6)
    def reference(days, window):
        frame = horizon_frame(data, int(days))
        result = {}
        for i, (start, end) in enumerate(zip(dates, dates[1:]), 1):
            if days == "30" and i == 36:
                _check(not frame.decision_time.between(start, end, inclusive="left").any(),
                       "December 2023 skip")
                result[str(i)] = (dict(status="skipped", test_start=start, test_end=end,
                                       reason="skipped_no_eligible_targets"), None)
                continue
            train, test, info = walk_forward_split(frame, start, end, window, "2015-01-01", 12)
            expected = dict(info, status="eligible", last_train_target=train.target_time.max(),
                            last_validation_target=test.target_time.max(), validation_classes=test.y.nunique())
            _check(expected["last_train_target"] < start and expected["last_validation_target"] < dates[-1],
                   f"purging {days} {window} {i}")
            result[str(i)] = (expected, (int(test.y.sum()), _rows_id(train), _rows_id(test)))
        return result
    return reference


def _metrics(row, total, positives, context):
    n, up, tn, fp, fn, tp = (int(row[k]) for k in COUNTS)
    _check(min(tn, fp, fn, tp) >= 0 and n == total == tn + fp + fn + tp
           and up == positives == tp + fn, f"counts {context}")
    ba, auc = _score(row["balanced_accuracy"]), _score(row["roc_auc"])
    if 0 < up < n:
        expected = (tp / up + tn / (n - up)) / 2
        _check(ba is not None and isclose(float(ba), expected, abs_tol=1e-12, rel_tol=0)
               and auc is not None, f"BA or AUC {context}")
    else:
        _check(ba is None and auc is None, f"single-class metrics {context}")


def _audit_options(cid, options, scores, valid, model):
    grid = [{}, *ParameterGrid(parameter_grid(model))]
    _check(set(options) == {(str(i),) for i in range(len(grid))}, f"grid coverage {cid}")
    _check(set(scores) == {(i, b) for i, in options for b in valid}, f"fold coverage {cid}")
    undefined = sum(info["validation_classes"] == 1 for info, _ in valid.values())
    for i, params in enumerate(grid):
        pid = str(i)
        row = options[pid,]
        _params(row["params"])
        _check(json.loads(row["params"]) == params and row["is_default"] == str(i == 0)
               and int(row["n_cv_folds"]) == len(valid)
               and int(row["undefined_ba_folds"]) == int(row["undefined_auc_folds"]) == undefined,
               f"option {cid} {i}")
        for block, (info, identities) in valid.items():
            fold = scores[pid, block]
            _check(fold["single_class"] == str(info["validation_classes"] == 1), f"classes {cid}")
            _metrics(fold, info["test_rows"], identities[0], f"{cid} {i} {block}")
        for field in COUNTS:
            _check(int(row[field]) == sum(int(scores[pid, b][field]) for b in valid),
                   f"pooled {field} {cid} {i}")
        _metrics(row, int(row["n_rows"]), int(row["n_up"]), f"pooled {cid} {i}")
    ranked = sorted(options.values(), key=lambda r: (
        -_score(r["balanced_accuracy"]), -_score(r["roc_auc"]), int(r["parameter_id"])))
    _check(all(int(r["parameter_rank"]) == i for i, r in enumerate(ranked, 1)), f"ranks {cid}")
    return ranked[0], undefined * len(grid)


def read_member(folder, registry, reference):
    """Validate one complete member run, then project default and winning options."""
    m = _manifest(folder, registry)
    members = {cid: registry[cid] for cid in m["candidate_ids"]}
    best = _index(folder, "best_parameters", FINAL, (), members)
    defaults = _index(folder, "default_reference", OPTION, (), members)
    options = _index(folder, "tuning_results", OPTION, ("parameter_id",), members)
    scores = _index(folder, "fold_scores", (*METRICS, "parameter_id", "block_id", "single_class"),
                    ("parameter_id", "block_id"), members)
    definitions = _index(folder, "fold_definitions", ("block_id", "status"), ("block_id",), members)
    summaries, folds = [], []
    fits = undefined = 0
    for cid, candidate in members.items():
        calendar = reference(candidate["horizon_days"], candidate["window_type"])
        _check(set(definitions[cid]) == {(b,) for b in calendar}, f"calendar {cid}")
        for block, (info, _) in calendar.items():
            actual = definitions[cid][block,]
            for key, expected in info.items():
                value = actual.get(key, "")
                if isinstance(expected, (str, pd.Timestamp)):
                    matches = value == str(expected)
                else:
                    matches = bool(value) and float(value) == expected
                _check(matches, f"{cid} {block} {key}")
        valid = {b: pair for b, pair in calendar.items() if pair[1] is not None}
        winner, missing = _audit_options(cid, options[cid], scores[cid], valid, candidate["model"])
        fits += len(scores[cid])
        undefined += missing
        default = defaults[cid][()]
        _check(default == options[cid]["0",], f"default {cid}")
        summary = best[cid][()]
        _params(summary["best_params"])
        _check(summary["best_params"] == winner["params"]
               and summary["best_cv_ba"] == winner["balanced_accuracy"]
               and summary["best_cv_auc"] == winner["roc_auc"]
               and summary["n_cv_folds"] == winner["n_cv_folds"], f"best {cid}")
        summaries.append(dict(summary, protocol_id=PROTOCOL, default_cv_ba=default["balanced_accuracy"],
                              default_cv_auc=default["roc_auc"]))
        for variant, option in (("default", default), ("tuned", winner)):
            for block, (_, (_, train_id, test_id)) in valid.items():
                definition = definitions[cid][block,]
                score = scores[cid][option["parameter_id"], block]
                folds.append(dict(
                    candidate_id=cid, variant=variant, protocol_id=PROTOCOL, fold_id=block,
                    train_rows_id=train_id, test_rows_id=test_id,
                    max_train_target_time=definition["last_train_target"],
                    max_test_target_time=definition["last_validation_target"],
                    test_start=definition["test_start"], test_end=definition["test_end"],
                    balanced_accuracy=score["balanced_accuracy"], roc_auc=score["roc_auc"],
                ))
    _check(m.get("planned_fits") == m.get("completed_fits") == fits, "fit totals")
    _check(m.get("undefined_ba_folds") == m.get("undefined_auc_folds") == undefined, "undefined totals")
    return summaries, folds
