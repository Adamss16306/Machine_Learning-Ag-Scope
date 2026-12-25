"""Project the frozen validation shortlist into the shared tuning registry."""

import csv
from collections import Counter, defaultdict
from decimal import Decimal, InvalidOperation
from itertools import product
from pathlib import Path


BASE = Path(__file__).resolve().parents[2] / "results/summary/feature_experiments"
SOURCE = BASE / "validation/analysis/tuning_candidates.csv"
REGISTRY = BASE / "tuning/selected_candidates.csv"
IDENTITY = ("candidate_id", "feature_set", "model", "horizon_days", "window_type")
FIELDS = (*IDENTITY, "validation_ba", "validation_auc")
MODELS = {"decision_tree": "dt", "naive_bayes": "nb", "random_forest": "rf",
          "svm": "svm", "xgboost": "xgb"}
FEATURES = {"compact": "compact", "compact_plus_return133": "forward",
            "backward_without_volume_relative_31": "backward"}
WINDOWS = {"rolling": "roll", "expanding": "exp"}
PAIRS = set(product(MODELS, ("1", "7", "30")))


def read_rows(path, required):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        names = reader.fieldnames or []
        if len(names) != len(set(names)) or set(required).difference(names):
            raise ValueError(f"Missing or duplicate columns in {path}")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError(f"Malformed row in {path}")
        return rows


def write_rows(path, rows, fields):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pair(row):
    return row["model"], row["horizon_days"]


def candidate_id(row):
    model, days = pair(row)
    if (model, days) not in PAIRS:
        raise ValueError(f"Unexpected model or horizon: {(model, days)}")
    try:
        return (f"{MODELS[model]}_{int(days):02d}d_{WINDOWS[row['window_type']]}_"
                f"{FEATURES[row['feature_set']]}")
    except KeyError as exc:
        raise ValueError(f"Unexpected window or feature set: {exc}") from exc


def project(source=SOURCE):
    raw = read_rows(source, (*IDENTITY[1:], "pair_rank", "balanced_accuracy", "roc_auc"))
    ranks = defaultdict(list)
    rows = []
    for original in raw:
        row = {field: original[field] for field in IDENTITY[1:]}
        row["candidate_id"] = candidate_id(row)
        for old, new in (("balanced_accuracy", "validation_ba"), ("roc_auc", "validation_auc")):
            try:
                score = Decimal(original[old])
            except InvalidOperation as exc:
                raise ValueError(f"Invalid {old}") from exc
            if not score.is_finite() or not 0 <= score <= 1:
                raise ValueError(f"Invalid {old}")
            row[new] = original[old]  # Retain the exact source text, including trailing zeros.
        ranks[pair(row)].append(original["pair_rank"])
        rows.append(row)
    if set(ranks) != PAIRS or any(sorted(r) != ["1", "2"] for r in ranks.values()):
        raise ValueError("Expected validation ranks 1 and 2 in each of the 15 pairs")
    if len(rows) != 30 or len({r["candidate_id"] for r in rows}) != 30:
        raise ValueError("Expected 30 unique candidate configurations")
    return rows


def verify(path=REGISTRY, source=SOURCE):
    rows = read_rows(path, FIELDS)
    if not rows or tuple(rows[0]) != FIELDS or rows != project(source):
        raise ValueError("Registry differs from the ordered validation shortlist")
    return rows


if __name__ == "__main__":
    if not REGISTRY.exists():
        write_rows(REGISTRY, project(), FIELDS)
    registered = verify()
    print(f"Verified {len(registered)} candidates in {len(PAIRS)} pairs at {REGISTRY}")
    print(dict(Counter(r["model"] for r in registered)))
