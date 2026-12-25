"""Pooled validation reports. This module does not train, tune or select a winner."""

from numbers import Integral

import pandas as pd

from src.evaluation import evaluate_predictions
from .inputs import BASE, CONFIG, PAIR, WINDOWS, Plan, coverage, validated_rows


METRICS = ["balanced_accuracy", "roc_auc", "accuracy", "precision", "recall", "f1"]
ORDER = METRICS[:2]
COUNTS = ["n_rows", "n_up", "tn", "fp", "fn", "tp"]
BIAS = ["actual_up_rate", "prediction_up_rate", "up_bias_pp"]


def _pool(data, keys):
    records = []
    for key, group in data.groupby(keys, observed=True, sort=True):
        scores = evaluate_predictions(group)
        actual = scores["n_up"] / scores["n_rows"]
        predicted = (scores["tp"] + scores["fp"]) / scores["n_rows"]
        records.append({
            **dict(zip(keys, key)),
            **scores,
            "actual_up_rate": actual,
            "prediction_up_rate": predicted,
            "up_bias_pp": 100 * (predicted - actual),
            "single_class": scores["n_up"] in (0, scores["n_rows"]),
        })
    return pd.DataFrame(records)


def _rank(frame, within=(), label="rank"):
    """Dense ranks. Only the primary and secondary metrics break performance ties."""
    keys = [*within, *ORDER]
    valid = frame.dropna(subset=ORDER)
    levels = valid[keys].drop_duplicates().sort_values(
        keys, ascending=[True] * len(within) + [False, False]
    )
    if within:
        ranks = levels.groupby(list(within), sort=False).cumcount() + 1
    else:
        ranks = range(1, len(levels) + 1)
    levels[label] = pd.array(ranks, dtype="Int64")
    result = frame.merge(levels, how="left", on=keys, validate="many_to_one")
    return result.sort_values([*within, label], kind="stable", ignore_index=True)


def _average(pooled, keys, within=()):
    """Equal weights for complete cells. Never drop an undefined metric from its mean."""
    groups = pooled.groupby(keys, observed=True)
    counts = groups.size()
    valid = groups[METRICS].count()
    means = groups[METRICS].mean().where(valid.eq(counts, axis=0))
    means["cells"] = counts
    means["defined_ba_cells"] = valid.balanced_accuracy
    means["defined_auc_cells"] = valid.roc_auc
    return _rank(means.reset_index(), within)


def _vs_baselines(scores, baselines, annual=False):
    """One matched comparison for every configuration and baseline signal."""
    keys = ["window_type", "horizon_days"] + (["year"] if annual else [])
    tables = []
    for name, ref in baselines.groupby("baseline", sort=True):
        metrics = ref.drop(columns="baseline").set_index(keys).add_prefix("baseline_")
        matched = scores.join(metrics, on=keys, validate="many_to_one")
        matched["baseline"] = name
        for metric in METRICS:
            matched[f"{metric}_delta"] = matched[metric] - matched[f"baseline_{metric}"]
        matched["ba_gain_pp"] = 100 * matched.balanced_accuracy_delta
        tables.append(matched)
    return pd.concat(tables, ignore_index=True)


def _windows(pooled):
    keys = ["feature_set", *PAIR]
    frames = []
    for window in WINDOWS:
        subset = pooled.loc[pooled.window_type == window].set_index(keys)
        frames.append(subset[METRICS + BIAS + COUNTS].add_prefix(window + "_"))
    paired = frames[0].join(frames[1], validate="one_to_one")
    for metric in METRICS + BIAS:
        paired[f"{metric}_delta"] = paired[f"expanding_{metric}"] - paired[f"rolling_{metric}"]
    paired["ba_change_pp"] = 100 * paired.balanced_accuracy_delta
    return paired.reset_index()


def _stability(yearly):
    groups = yearly.groupby(CONFIG)
    defined = groups.balanced_accuracy.count()
    complete = defined.eq(groups.size())
    result = pd.DataFrame({
        "years": groups.size(),
        "defined_years": defined,
        "yearly_ba_mean": groups.balanced_accuracy.mean().where(complete),
        "yearly_ba_min": groups.balanced_accuracy.min().where(complete),
        "yearly_ba_max": groups.balanced_accuracy.max().where(complete),
        "yearly_ba_sd_pp": 100 * groups.balanced_accuracy.std(ddof=0).where(complete),
    })
    return result.reset_index()


def analyze(predictions, baselines, *, plan=Plan(), expected_rows=None, top_k=2):
    """Validate both windows, then return aggregate tables without writing any files."""
    if isinstance(top_k, bool) or not isinstance(top_k, Integral) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    models, base = validated_rows(predictions, baselines, plan, expected_rows)
    pooled = _pool(models, CONFIG)
    references = _pool(base, BASE)
    annual = _pool(models.assign(year=models.decision_time.dt.year), CONFIG + ["year"])
    annual_ref = _pool(base.assign(year=base.decision_time.dt.year), BASE + ["year"])
    stability = _stability(annual)
    configurations = _rank(_rank(pooled, PAIR, "pair_rank"))
    shortlist = configurations.loc[configurations.pair_rank.le(top_k)].merge(
        stability, on=CONFIG, validate="one_to_one"
    )
    shortlist = _vs_baselines(shortlist, references).sort_values(
        [*PAIR, "pair_rank", "baseline"], ignore_index=True
    )
    return {
        "monthly_coverage": coverage(base, plan),
        "overall": _average(pooled, ["feature_set", "window_type"]),
        "model_horizon": _average(pooled, PAIR),
        "by_model": _average(pooled, ["model"]),
        "by_horizon": _average(pooled, ["horizon_days"]),
        "configurations": configurations,
        "window_comparison": _windows(pooled),
        "yearly": _rank(annual, ["year"]),
        "yearly_overall": _average(annual, ["year", "feature_set", "window_type"], ["year"]),
        "stability": stability,
        "vs_baselines": _vs_baselines(pooled, references),
        "yearly_vs_baselines": _vs_baselines(annual, annual_ref, annual=True),
        "tuning_candidates": shortlist,
    }
