"""Exercise the registry and post-run checks with synthetic CV outputs only."""

from collections import Counter
from decimal import Decimal

import pytest

from src.tuning_analysis.__main__ import main
from src.tuning_analysis.analysis import FINAL, FOLD, SUMMARY, combine, reviewed_rows
from src.tuning_analysis.registry import (
    FIELDS, IDENTITY, PAIRS, SOURCE, pair, project, read_rows, verify, write_rows,
)


def test_registry_preserves_original_precision_names_and_order(tmp_path):
    original = read_rows(SOURCE, ("pair_rank",))
    registered = verify()
    assert len(registered) == len({r["candidate_id"] for r in registered}) == 30
    assert Counter(map(pair, registered)) == Counter({p: 2 for p in PAIRS})
    assert Counter(r["model"] for r in registered) == {m: 6 for m, _ in PAIRS}
    for before, after in zip(original, registered, strict=True):
        assert tuple(after) == FIELDS
        assert all(after[k] == before[k] for k in IDENTITY[1:])
        assert after["validation_ba"] == before["balanced_accuracy"]
        assert after["validation_auc"] == before["roc_auc"]
    reverse = tmp_path / "reordered.csv"
    write_rows(reverse, reversed(original), list(original[0]))
    assert project(reverse) == registered[::-1]


@pytest.mark.parametrize("error", ["missing", "duplicate", "rank", "score"])
def test_registry_rejects_bad_shortlist(tmp_path, error):
    rows = read_rows(SOURCE, ("pair_rank",))
    if error == "missing":
        rows.pop()
    elif error == "duplicate":
        rows[1] = {**rows[0], "pair_rank": "2"}
    elif error == "rank":
        rows[0]["pair_rank"] = "3"
    else:
        rows[0]["roc_auc"] = "NaN"
    source = tmp_path / "bad.csv"
    write_rows(source, rows, list(rows[0]))
    with pytest.raises(ValueError):
        project(source)


@pytest.fixture
def example(tmp_path):
    """Three disjoint submissions with two folds and one undefined AUC per candidate."""
    folders = [tmp_path / f"member_{i}" for i in range(3)]
    summaries, folds = [[] for _ in folders], [[] for _ in folders]
    for i, r in enumerate(verify()):
        j = i % 3
        summaries[j].append({
            **{key: r[key] for key in IDENTITY},
            "best_params": '{"model__depth":3}', "n_cv_folds": "2",
            "best_cv_ba": "0.55", "best_cv_auc": "0.58" if i % 2 else "0.57",
            "default_cv_ba": "0.51", "default_cv_auc": "0.52", "protocol_id": "example",
        })
        for variant in ("default", "tuned"):
            for number, year in enumerate((2021, 2022)):
                folds[j].append({
                    "candidate_id": r["candidate_id"], "variant": variant,
                    "protocol_id": "example", "fold_id": str(number),
                    "train_rows_id": f"{r['window_type']}-{number}",
                    "test_rows_id": f"test-{number}",
                    "max_train_target_time": f"{year-1}-12-31T00:00:00Z",
                    "test_start": f"{year}-01-01T00:00:00Z",
                    "test_end": f"{year}-02-01T00:00:00Z",
                    "max_test_target_time": f"{year}-02-15T00:00:00Z",
                    "balanced_accuracy": ("0.50", "0.52")[number] if variant == "default"
                    else ("0.53", "0.57")[number],
                    "roc_auc": "" if number == 0 else (
                        "0.52" if variant == "default" else summaries[j][-1]["best_cv_auc"]
                    ),
                })

    def save():
        for folder, s, f in zip(folders, summaries, folds):
            write_rows(folder / "summary.csv", s, SUMMARY)
            write_rows(folder / "folds.csv", reversed(f), FOLD)
        return folders

    return summaries, folds, save


def test_member_order_auc_tiebreaks_paired_gains_and_coverage(example):
    _, _, save = example
    folders = save()
    rows = combine(folders)
    assert rows == combine(folders[::-1])
    assert len(rows) == 30
    for row in rows:
        assert row["pair_rank"] == (1 if row["best_cv_auc"] == "0.58" else 2)
        assert row["ba_gain_pp"] == Decimal("4")
        assert row["tuned_ba_sd_pp"] == pytest.approx(2)
        assert row["tuned_auc_undefined"] == row["default_auc_defined"] == 1
        assert row["tuned_auc_sd_pp"] == ""


@pytest.mark.parametrize(("error", "match"), [
    ("missing", "Missing candidates"), ("duplicate", "Duplicate candidate"),
    ("unknown", "Unknown candidate"), ("model", "metadata"), ("feature_set", "metadata"),
    ("horizon_days", "metadata"), ("window_type", "metadata"),
    ("json", "property name"), ("array", "JSON"), ("nan", "JSON"),
    ("duplicate_key", "Duplicate JSON"), ("score", "outside"),
    ("fold_count", "Missing folds"), ("duplicate_fold", "duplicate fold"),
    ("protocol", "protocol"), ("rows", "split"), ("calendar", "protocol"),
    ("unpurged", "purging"), ("future", "2024"), ("coverage", "coverage"),
    ("imputed", "no defined folds"),
])
def test_reject_incomplete_or_incompatible_submissions(example, error, match):
    summaries, folds, save = example
    s, f = summaries[0][0], folds[0][0]
    if error == "missing":
        summaries[0].pop(0)
        del folds[0][:4]
    elif error == "duplicate":
        summaries[1].append(s)
    elif error == "unknown":
        s["candidate_id"] = "new"
    elif error in IDENTITY:
        s[error] = "wrong"
    elif error == "json":
        s["best_params"] = "{'depth':3}"
    elif error == "array":
        s["best_params"] = "[0]"
    elif error == "nan":
        s["best_params"] = '{"x":NaN}'
    elif error == "duplicate_key":
        s["best_params"] = '{"x":1,"x":2}'
    elif error == "score":
        s["best_cv_ba"] = "1.1"
    elif error == "fold_count":
        folds[0].pop(0)
    elif error == "duplicate_fold":
        folds[0].append(f)
    elif error == "protocol":
        f["protocol_id"] = "other"
    elif error == "rows":
        f["train_rows_id"] = "other"
    elif error == "calendar":
        f["test_rows_id"] = folds[0][2]["test_rows_id"] = "other"
    elif error == "unpurged":
        f["max_train_target_time"] = f["test_start"]
    elif error == "future":
        f["max_test_target_time"] = "2024-01-01T00:00:00Z"
    elif error == "coverage":
        f["roc_auc"] = "0.5"
    elif error == "imputed":
        folds[0][1]["roc_auc"] = ""
    with pytest.raises(ValueError, match=match):
        combine(save())


def test_no_automatic_selection_and_exact_review_schema(example, tmp_path):
    _, _, save = example
    folders = save()
    args = [str(path) for path in folders]
    main([*args, "--output", str(tmp_path / "analysis")])
    assert {p.name for p in (tmp_path / "analysis").iterdir()} == {"combined_tuning.csv"}
    rows = combine(folders)
    ids = [r["candidate_id"] for r in rows if r["pair_rank"] == 2]
    # A deliberate rank-two choice verifies that the exporter follows the review.
    decisions = tmp_path / "review.csv"
    write_rows(decisions, [{"candidate_id": cid} for cid in ids], ["candidate_id"])
    main([*args, "--output", str(tmp_path / "reviewed"), "--reviewed-ids", str(decisions)])
    path = tmp_path / "reviewed/selected_configurations.csv"
    result = read_rows(path, FINAL)
    assert len(result) == 15 and tuple(result[0]) == FINAL
    assert [r["candidate_id"] for r in result] == ids
    assert set(map(pair, result)) == PAIRS
    for invalid in (ids[:-1], ids[:-1] + ids[:1], ids[:-1] + ["unknown"],
                    ids[:-1] + [rows[0]["candidate_id"]]):
        with pytest.raises(ValueError):
            reviewed_rows(rows, invalid)


def test_ba_is_primary_and_exact_ties_share_a_rank(example):
    summaries, _, save = example
    summaries[0][0]["best_cv_ba"] = "0.56"
    summaries[2][0]["best_cv_auc"] = "0.58"
    rows = combine(save())
    assert rows[0]["best_cv_ba"] == "0.56" and rows[0]["pair_rank"] == 1
    assert rows[2]["pair_rank"] == rows[3]["pair_rank"] == 1


def test_undefined_auc_is_reported_without_filling_or_exporting(example):
    summaries, folds, save = example
    for group, part in zip(summaries, folds):
        for row in group:
            row["best_cv_auc"] = row["default_cv_auc"] = ""
        for fold in part:
            fold["roc_auc"] = ""
    rows = combine(save())
    assert all(r["tuned_auc_undefined"] == 2 and r["pair_rank"] == "" for r in rows)
    assert all(r["auc_gain_pp"] == "" and r["best_cv_auc"] == "" for r in rows)
    with pytest.raises(ValueError, match="unscored"):
        reviewed_rows(rows, [r["candidate_id"] for r in rows[::2]])


def test_protocol_must_match_between_both_candidates_in_a_pair(example):
    summaries, folds, save = example
    summaries[0][0]["protocol_id"] = "different"
    for f in folds[0][:4]:
        f["protocol_id"] = "different"
    with pytest.raises(ValueError, match="protocol"):
        combine(save())
