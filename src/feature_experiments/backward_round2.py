"""Summarize the six Round 2 deletions without fitting any models."""

import argparse
import json
from pathlib import Path

import pandas as pd

from src.evaluation import evaluate_predictions


ROOT = Path(__file__).resolve().parents[2] / "results/summary/feature_experiments/feature_sets"
REFERENCE = "backward_without_volume_relative_31"
REPORT = ROOT / "backward_round2"
PAIR = ["model", "horizon_days"]
METRICS = ["balanced_accuracy", "accuracy", "roc_auc", "f1"]
BA = "balanced_accuracy"


def exclude_2017(folder):
    """Pool retained predictions within each pair before computing all metrics."""
    predictions = pd.read_csv(
        folder / "predictions.csv",
        usecols=PAIR + ["decision_time", "target_time", "y_true", "y_pred", "score"],
        parse_dates=["decision_time", "target_time"],
    )
    years = predictions.decision_time.dt.year
    if (
        set(years) != set(range(2016, 2021))
        or not predictions.target_time.gt(predictions.decision_time).all()
        or not predictions.target_time.dt.year.le(2020).all()
    ):
        raise ValueError(f"Unexpected screening dates in {folder.name}")
    rows = []
    for (model, days), group in predictions.loc[years != 2017].groupby(PAIR):
        scores = evaluate_predictions(group)
        rows.append({
            "feature_set": folder.name, "model": model, "horizon_days": days,
            **{k: scores[k] for k in ["n_rows", "tn", "fp", "fn", "tp", *METRICS]},
        })
    return pd.DataFrame(rows)


def compare(frame, keys):
    """Average pair metrics and compare each group to its matching reference."""
    grouped = frame.groupby(["feature_set", *keys], as_index=False)[METRICS].mean()
    baseline = grouped.loc[grouped.feature_set == REFERENCE, [*keys, BA]]
    if keys:
        grouped = grouped.merge(
            baseline.rename(columns={BA: "reference_ba"}), on=keys, validate="many_to_one",
            how="left",
        )
    else:
        grouped["reference_ba"] = baseline[BA].item()
    if grouped.isna().any().any():
        raise ValueError("Missing metrics or unmatched reference")
    grouped["ba_change_pp"] = 100 * (grouped[BA] - grouped.reference_ba)
    return grouped


def check_grid(table, dimensions, name):
    """Reject missing, extra or repeated evaluations before averaging."""
    expected = pd.MultiIndex.from_product(dimensions.values(), names=list(dimensions))
    actual = table.set_index(list(dimensions)).index
    if not actual.is_unique or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError(f"Incomplete or duplicated evaluation grid for {name}")


def summarize(from_predictions=False):
    reference = json.loads((ROOT / REFERENCE / "manifest.json").read_text())
    start = reference["features"]
    config = reference["config"]
    grid = {"model": config["models"], "horizon_days": config["targets"]["horizons"]}
    removed = {REFERENCE: "none", **{f"backward_r2_without_{f}": f for f in start}}
    pooled, yearly = [], []
    for name, feature in removed.items():
        folder = ROOT / name
        manifest = json.loads((folder / "manifest.json").read_text())
        if manifest["feature_set"] != name or manifest["config"] != config:
            raise ValueError(f"Inconsistent experiment settings for {name}")
        if manifest["features"] != [f for f in start if f != feature]:
            raise ValueError(f"Unexpected feature list for {name}")
        scores = pd.read_csv(folder / "pooled_summary.csv")
        annual_scores = pd.read_csv(folder / "yearly_metrics.csv")
        check_grid(scores, grid, name)
        check_grid(annual_scores, {**grid, "year": range(2016, 2021)}, name)
        pooled.append(scores.assign(feature_set=name))
        yearly.append(annual_scores.assign(feature_set=name))
    pooled = pd.concat(pooled, ignore_index=True)
    yearly = pd.concat(yearly, ignore_index=True)
    sensitivity_path = REPORT / "excluding_2017_by_pair.csv"
    if from_predictions:
        sensitivity = pd.concat([exclude_2017(ROOT / key) for key in removed], ignore_index=True)
    else:
        sensitivity = pd.read_csv(sensitivity_path)
    if any(frame[METRICS].isna().any().any() for frame in (pooled, yearly, sensitivity)):
        raise ValueError("Missing pair metrics would change comparison weights")

    # Cross-check the sensitivity sample against the four retained annual tables.
    counts = ["n_rows", "tn", "fp", "fn", "tp"]
    keys = ["feature_set", *PAIR]
    expected = yearly.loc[yearly.year != 2017].groupby(keys)[counts].sum()
    pd.testing.assert_frame_equal(expected, sensitivity.set_index(keys)[counts].sort_index())

    pairs = compare(pooled, PAIR)
    annual = compare(yearly, ["year"])
    summary = compare(pooled, []).set_index("feature_set")
    summary["pair_wins"] = pairs.ba_change_pp.gt(0).groupby(pairs.feature_set).sum()
    summary["year_wins"] = annual.ba_change_pp.gt(0).groupby(annual.feature_set).sum()
    summary["yearly_ba_sd_pp"] = 100 * annual.groupby("feature_set")[BA].std(ddof=0)
    excluded = compare(sensitivity, []).set_index("feature_set")
    summary = summary.join(excluded.drop(columns="reference_ba").add_suffix("_excl_2017"))
    summary = summary.sort_values(BA, ascending=False).reset_index()
    REPORT.mkdir(exist_ok=True)
    if from_predictions:
        sensitivity.to_csv(sensitivity_path, index=False)
    for name, table in [
        ("removal_summary", summary),
        ("model_horizon_comparison", pairs),
        ("by_model", compare(pooled, ["model"])),
        ("by_horizon", compare(pooled, ["horizon_days"])),
        ("by_year", annual),
    ]:
        table.insert(1, "removed_feature", table.feature_set.map(removed))
        table.to_csv(REPORT / f"{name}.csv", index=False, float_format="%.12g")
    print(summary.drop(columns="feature_set").to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-predictions", action="store_true",
        help="Rebuild the sensitivity input from all seven local prediction files.",
    )
    summarize(parser.parse_args().from_predictions)
