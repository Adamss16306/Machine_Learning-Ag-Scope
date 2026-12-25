"""Build the approved development comparison and proposals for team review."""

import argparse
from collections import defaultdict
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory

from .analysis import combine
from .registry import IDENTITY, REGISTRY, pair, read_rows, verify, write_rows

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "results/summary/hyperparameter_tuning"
RUNS = {"sara": "7eda981", "svm": "7eda981", "adam": "62f3bb1", "xgboost_verified": "e726af9"}
FILES = ("best_parameters.csv", "default_reference.csv", "fold_definitions.csv",
         "fold_scores.csv", "manifest.json", "tuning_results.csv")
YEARS = (2021, 2022, 2023)
CLOSE_PP = Decimal("0.10")  # Review prompt only. The ranking is unchanged.


def approved_folders():
    pins = read_rows(BASE / "approved_inputs.csv", ("path", "source_commit", "sha256_lf"))
    expected = {REGISTRY.relative_to(ROOT).as_posix(): "41e01cc"}
    for folder, revision in RUNS.items():
        for name in FILES:
            expected[(BASE / folder / name).relative_to(ROOT).as_posix()] = revision
    if len(pins) != len(expected) or {p["path"] for p in pins} != set(expected):
        raise ValueError("Expected exactly the registry and four six-file submissions")
    for pin in pins:
        path = pin["path"]
        digest = sha256((ROOT / path).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        if digest != pin["sha256_lf"] or not pin["source_commit"].startswith(expected[path]):
            raise ValueError(f"Unapproved input: {path}")
    return [BASE / name for name in RUNS]


def annual_metrics(rows):
    """Pool confusion counts across every eligible month, including single-class months."""
    tn, fp, fn, tp = (sum(int(r[k]) for r in rows) for k in ("tn", "fp", "fn", "tp"))
    ba = ((tp / (tp + fn) + tn / (tn + fp)) / 2 if tp + fn and tn + fp else None)
    auc = [float(r["roc_auc"]) for r in rows if r["roc_auc"] != ""]
    return ba, mean(auc) if auc else None, len(auc), (tn, fp, fn, tp)


def annual_table(folders, combined):
    grouped = defaultdict(list)
    for folder in folders:
        options = read_rows(folder / "tuning_results.csv", ("candidate_id", "parameter_rank", "parameter_id"))
        best = {r["candidate_id"]: r["parameter_id"] for r in options if r["parameter_rank"] == "1"}
        dates = {(r["candidate_id"], r["block_id"]): int(r["test_start"][:4])
                 for r in read_rows(folder / "fold_definitions.csv", ("test_start", "status"))
                 if r["status"] == "eligible"}
        for row in read_rows(folder / "fold_scores.csv", ("candidate_id", "parameter_id", "block_id")):
            cid = row["candidate_id"]
            year = dates[cid, row["block_id"]]
            if year not in YEARS:
                raise ValueError("Unexpected development year")
            for variant, pid in (("default", "0"), ("tuned", best[cid])):
                if row["parameter_id"] == pid:
                    grouped[cid, year, variant].append(row)
    result = []
    for item in combined:
        cid = item["candidate_id"]
        for year in YEARS:
            entry = {key: item[key] for key in IDENTITY}
            entry["year"] = year
            for variant in ("default", "tuned"):
                folds = grouped[cid, year, variant]
                ba, auc, defined, counts = annual_metrics(folds)
                for key, value in (("folds", len(folds)), ("defined_months", defined),
                                   ("rows", sum(counts)), ("up", counts[2] + counts[3])):
                    if not folds or entry.setdefault(key, value) != value:
                        raise ValueError(f"Annual coverage mismatch: {cid} {year}")
                entry[variant + "_ba"] = ba
                entry[variant + "_mean_monthly_auc"] = auc
                for key, value in zip(("tn", "fp", "fn", "tp"), counts):
                    entry[variant + "_" + key] = value
            for metric in ("ba", "mean_monthly_auc"):
                a, b = entry["default_" + metric], entry["tuned_" + metric]
                entry[metric + "_gain_pp"] = None if None in (a, b) else 100 * (b - a)
            result.append(entry)
    return result


def proposals(combined, annual):
    """Make explicit, non-binding proposals without changing the shared dense ranks."""
    from src.feature_experiments.feature_set_runner import load_feature_sets

    sizes = {k: len(v["features"]) for k, v in load_feature_sets().items()}
    groups = defaultdict(list)
    years = {(r["candidate_id"], r["year"]): r["tuned_ba"] for r in annual}
    for row in combined:
        groups[pair(row)].append(row)
    results = []
    for (model, days), rows in groups.items():
        if len(rows) != 2 or not all(r["pair_rank"] for r in rows):
            raise ValueError("Every pair must contain two scored candidates")
        a, b = sorted(rows, key=lambda r: (r["pair_rank"], sizes[r["feature_set"]], r["candidate_id"]))
        gap = 100 * (Decimal(a["best_cv_ba"]) - Decimal(b["best_cv_ba"]))
        auc_gap = 100 * (Decimal(a["best_cv_auc"]) - Decimal(b["best_cv_auc"]))
        yearly = [100 * (years[a["candidate_id"], y] - years[b["candidate_id"], y]) for y in YEARS]
        flags = []
        if a["pair_rank"] == b["pair_rank"]:
            if sizes[a["feature_set"]] == sizes[b["feature_set"]]:
                raise ValueError("Exact tie with equal feature counts requires a new review decision")
            flags.append("exact tie")
            reason = "Fewer features in exact tie"
        else:
            reason = "Higher pooled BA" if gap else "Higher pooled ROC-AUC on equal BA"
            if gap < CLOSE_PP:
                flags.append("BA margin under 0.10 pp")
            if auc_gap < 0:
                flags.append("alternative has higher AUC")
            if sum(v < 0 for v in yearly) >= 2:
                flags.append("alternative leads in two or more years")
        results.append(dict(
            model=model, horizon_days=days, proposed_id=a["candidate_id"], alternative_id=b["candidate_id"],
            feature_set=a["feature_set"], window_type=a["window_type"], proposed_params=a["best_params"],
            proposed_ba=a["best_cv_ba"], alternative_ba=b["best_cv_ba"], ba_margin_pp=gap,
            proposed_auc=a["best_cv_auc"], alternative_auc=b["best_cv_auc"], auc_margin_pp=auc_gap,
            proposed_ba_sd_pp=a["tuned_ba_sd_pp"], alternative_ba_sd_pp=b["tuned_ba_sd_pp"],
            **{f"ba_margin_{y}_pp": v for y, v in zip(YEARS, yearly)},
            reason=reason, review_flags=" | ".join(flags), approval="pending"))
    return results


def build():
    folders = approved_folders()
    combined = combine(folders)
    registry = {r["candidate_id"]: r for r in verify()}
    fits = sum(json.loads((p / "manifest.json").read_text())["completed_fits"] for p in folders)
    if fits != 8988 or len(combined) != 30:
        raise ValueError("Unexpected candidate or fit coverage")
    for row in combined:
        original = registry[row["candidate_id"]]
        for metric in ("ba", "auc"):
            diff = Decimal(row["default_cv_" + metric]) - Decimal(original["validation_" + metric])
            if abs(diff) > Decimal("1e-12"):
                raise ValueError(f"Validation mismatch for {row['candidate_id']} {metric}")
    annual = annual_table(folders, combined)
    return {"combined_tuning.csv": combined, "yearly_performance.csv": annual,
            "recommendations.csv": proposals(combined, annual)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New directory for review tables")
    target = parser.parse_args().output
    if target.exists():
        parser.error("Use a new output directory")
    tables = build()
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as temp:
        stage = Path(temp) / "tables"
        for name, rows in tables.items():
            write_rows(stage / name, rows, list(rows[0]))
        stage.rename(target)
    print(f"Verified 30 candidates, 8,988 fits and 15 pending proposals in {target}")


if __name__ == "__main__":
    main()
