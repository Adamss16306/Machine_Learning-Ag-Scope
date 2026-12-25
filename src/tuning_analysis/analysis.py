"""Audit shared CV outputs without running a search or making a selection."""

from collections import defaultdict
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
import json
from statistics import pstdev

from .registry import IDENTITY, PAIRS, pair, read_rows, verify


FINAL = (*IDENTITY, "best_params", "best_cv_ba", "best_cv_auc", "n_cv_folds")
SUMMARY = (*FINAL, "protocol_id", "default_cv_ba", "default_cv_auc")
FOLD = (
    "candidate_id", "variant", "protocol_id", "fold_id", "train_rows_id", "test_rows_id",
    "max_train_target_time", "test_start", "test_end", "max_test_target_time",
    "balanced_accuracy", "roc_auc",
)
CUTOFF = datetime(2024, 1, 1, tzinfo=timezone.utc)


def _params(text):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError("Duplicate JSON parameter")
        return dict(items)

    def invalid(value):
        raise ValueError(f"Invalid JSON number: {value}")

    value = json.loads(text, object_pairs_hook=unique, parse_constant=invalid)
    if not isinstance(value, dict) or not all(k.strip() for k in value):
        raise ValueError("best_params must be a JSON object with named parameters")
    # Reject overflow such as 1e999 and nested non-finite values.
    json.dumps(value, allow_nan=False)


def _score(value):
    if value == "":
        return None
    try:
        x = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f"Invalid score: {value!r}") from exc
    if not x.is_finite() or not 0 <= x <= 1:
        raise ValueError(f"Score outside [0, 1]: {value!r}")
    return x


def _time(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Fold timestamps must include a UTC offset")
    return dt.astimezone(timezone.utc)


def _fold_key(row):
    train, start, end, target = (
        _time(row[key]) for key in
        ("max_train_target_time", "test_start", "test_end", "max_test_target_time")
    )
    if not (train < start < end <= CUTOFF and start < target < CUTOFF):
        raise ValueError("Fold violates purging or the 2024 cutoff")
    if not all(row[k].strip() for k in ("fold_id", "train_rows_id", "test_rows_id")):
        raise ValueError("Missing fold or row identity")
    test = (start, end, target, row["test_rows_id"])
    return test, train, row["train_rows_id"]


def _load(folders, registry):
    """Use one input format across a comparison and verify native outputs before pooling."""
    summaries, folds = {}, defaultdict(dict)
    folders = list(folders)
    native = any((p / "manifest.json").exists() or (p / "best_parameters.csv").exists()
                 for p in folders)
    if native:
        from .runner import read_member, split_reference
        reference = split_reference()
    for folder in folders:
        ids = set()
        if native:
            member_rows, member_folds = read_member(folder, registry, reference)
        else:
            member_rows = read_rows(folder / "summary.csv", SUMMARY)
            member_folds = read_rows(folder / "folds.csv", FOLD)
        for row in member_rows:
            cid = row["candidate_id"]
            if cid in summaries:
                raise ValueError(f"Duplicate candidate: {cid}")
            if cid not in registry or any(row[k] != registry[cid][k] for k in IDENTITY):
                raise ValueError(f"Unknown candidate or inconsistent metadata: {cid}")
            if not row["protocol_id"].strip():
                raise ValueError(f"Missing protocol_id for {cid}")
            _params(row["best_params"])
            summaries[cid] = {key: row[key] for key in SUMMARY}
            ids.add(cid)
        if not ids:
            raise ValueError(f"Empty member summary in {folder}")
        for row in member_folds:
            cid = row["candidate_id"]
            if cid not in ids or row["protocol_id"] != summaries[cid]["protocol_id"]:
                raise ValueError(f"Unmatched member or CV protocol: {cid}")
            if any(row[k] != registry[cid][k] for k in IDENTITY[1:] if k in row):
                raise ValueError(f"Inconsistent fold metadata: {cid}")
            key = row["variant"], row["fold_id"]
            if key[0] not in ("default", "tuned") or key in folds[cid]:
                raise ValueError(f"Invalid or duplicate fold: {cid} {key}")
            folds[cid][key] = row
    missing = registry.keys() - summaries.keys()
    if missing:
        raise ValueError(f"Missing candidates: {sorted(missing)}")
    return summaries, folds


def _audit_folds(row, folds):
    cid = row["candidate_id"]
    ids = sorted({fold for variant, fold in folds})
    if not ids or str(len(ids)) != row["n_cv_folds"] or len(folds) != 2 * len(ids):
        raise ValueError(f"Missing folds or wrong n_cv_folds: {cid}")
    calendar = {}
    for fold_id in ids:
        tuned = _fold_key(folds["tuned", fold_id])
        default = _fold_key(folds["default", fold_id])
        if tuned != default:
            raise ValueError(f"Different default and tuned split: {cid} {fold_id}")
        calendar[fold_id] = tuned[0]
    if len({v[3] for v in calendar.values()}) != len(ids):
        raise ValueError(f"Repeated test rows within candidate: {cid}")
    if len({v[:2] for v in calendar.values()}) != len(ids):
        raise ValueError(f"Repeated test period within candidate: {cid}")

    # Preserve the runner's aggregate scores. Fold statistics are diagnostics only.
    for metric, column in (("ba", "balanced_accuracy"), ("auc", "roc_auc")):
        masks = []
        for variant, prefix in (("default", "default"), ("tuned", "best")):
            scores = [_score(folds[variant, f][column]) for f in ids]
            defined = [x for x in scores if x is not None]
            masks.append(tuple(x is not None for x in scores))
            summary = _score(row[f"{prefix}_cv_{metric}"])
            if not defined and summary is not None:
                raise ValueError(f"Reported {metric} with no defined folds: {cid}")
            row[f"{variant}_{metric}_defined"] = len(defined)
            row[f"{variant}_{metric}_undefined"] = len(ids) - len(defined)
            row[f"{variant}_{metric}_sd_pp"] = (
                100 * pstdev(map(float, defined)) if len(defined) >= 2 else ""
            )
        if masks[0] != masks[1]:
            raise ValueError(f"Different default and tuned {metric} coverage: {cid}")
        row[f"{metric}_defined_folds"] = json.dumps(
            [f for f, ok in zip(ids, masks[0]) if ok], separators=(",", ":")
        )
        best = _score(row[f"best_cv_{metric}"])
        default = _score(row[f"default_cv_{metric}"])
        row[f"{metric}_gain_pp"] = "" if None in (best, default) else 100 * (best - default)
    return row["protocol_id"], calendar, row["ba_defined_folds"], row["auc_defined_folds"]


def combine(folders):
    """Return one audited row per candidate with ranks within model and horizon."""
    registry = {r["candidate_id"]: r for r in verify()}
    summaries, folds = _load(folders, registry)
    protocols = {}
    groups = defaultdict(list)
    for cid in registry:
        row = summaries[cid]
        key = pair(row)
        contract = _audit_folds(row, folds[cid])
        if protocols.setdefault(key, contract) != contract:
            raise ValueError(f"Different CV protocol, test rows or coverage for {key}")
        groups[key].append(row)

    result = []
    for group in groups.values():
        def score_key(row):
            return _score(row["best_cv_ba"]), _score(row["best_cv_auc"])

        eligible = {score_key(r) for r in group if None not in score_key(r)}
        ranks = {scores: i for i, scores in enumerate(sorted(eligible, reverse=True), 1)}
        for row in group:
            row["pair_rank"] = ranks.get(score_key(row), "")
        result.extend(sorted(group, key=lambda r: r["pair_rank"] or float("inf")))
    return result


def reviewed_rows(results, ids):
    """Project the team's explicit decisions, never the automatically computed ranks."""
    lookup = {r["candidate_id"]: r for r in results}
    if len(ids) != len(PAIRS) or len(set(ids)) != len(PAIRS) or set(ids) - lookup.keys():
        raise ValueError("Expected exactly 15 distinct reviewed registry IDs")
    rows = [lookup[cid] for cid in ids]
    if {pair(row) for row in rows} != PAIRS:
        raise ValueError("Expected one reviewed configuration per model and horizon")
    if any(not r["pair_rank"] for r in rows):
        raise ValueError("Review contains an unscored configuration")
    return [{k: row[k] for k in FINAL} for row in rows]
