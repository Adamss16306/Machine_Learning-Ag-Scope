from itertools import combinations
import numpy as np
import pandas as pd
from sklearn.metrics import (
 accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
 matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)
from dashboard import SEED
from dashboard.models import MODEL_NAMES
WINDOWS = ("expanding", "rolling")

BASELINES = ("AlwaysUp", "TrainMajority", "PreviousPeriod")

def metric_row(y, prediction, probability):
    return {
        "n": len(y),
        "accuracy": accuracy_score(y, prediction),
        "balanced_accuracy": balanced_accuracy_score(y, prediction),
        "f1": f1_score(y, prediction, zero_division=0),
        "mcc": matthews_corrcoef(y, prediction),
        "precision": precision_score(y, prediction, zero_division=0),
        "recall": recall_score(y, prediction, zero_division=0),
        "roc_auc": roc_auc_score(y, probability) if np.unique(y).size == 2 else np.nan,
    }

def prediction_frame(test, label, probability, **metadata):
    return pd.DataFrame({
        "timestamp": test["timestamp"].to_numpy(),
        "y": test["y"].to_numpy(),
        "prediction": label,
        "probability": probability,
        **metadata,
    })

def evaluate_predictions(frame):
    return metric_row(frame["y"], frame["prediction"], frame["probability"])

def baseline_predictions(train, test, **metadata):
    majority = int(train["y"].mean() >= 0.5)
    labels = {
        "AlwaysUp": np.ones(len(test), dtype=int),
        "TrainMajority": np.full(len(test), majority, dtype=int),
        "PreviousPeriod": test["previous"].fillna(majority).to_numpy(dtype=int),
    }
    return pd.concat([
        prediction_frame(test, values, values.astype(float), model=name, **metadata)
        for name, values in labels.items()
    ], ignore_index=True)

def confusion_values(y, predictions):
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()
    return dict(tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))

def summarize(predictions, keys):
    rows = []
    for group_keys, group in predictions.groupby(keys, sort=True):
        rows.append({**dict(zip(keys, group_keys)), **evaluate_predictions(group)})
    return pd.DataFrame(rows)

def year_selection(predictions):
    model_predictions = predictions.loc[predictions["model"].isin(MODEL_NAMES)]
    choices, selected = [], []
    for horizon, group in model_predictions.groupby("horizon"):
        for year in sorted(group["year"].unique()):
            # The selection decision is made at January 1 UTC.
            boundary = pd.Timestamp(year=int(year), month=1, day=1, tz="UTC")
            history = group.loc[group["year"].lt(year) & group["target_time"].lt(boundary)]
            if history.empty:
                choices.append({
                    "horizon": horizon, "year": year, "status": "No prior OOS history",
                })
                continue
            ranking = summarize(history, ["window", "model"]).sort_values(
                ["balanced_accuracy", "accuracy", "window", "model"],
                ascending=[False, False, True, True],
            )
            choice = ranking.iloc[0]
            mask = (
                group["year"].eq(year)
                & group["window"].eq(choice["window"])
                & group["model"].eq(choice["model"])
            )
            current = group.loc[mask]
            choices.append({
                "horizon": horizon, "year": year, "status": "Selected",
                "window": choice["window"], "model": choice["model"],
                "prior_n": choice["n"], "prior_f1": choice["f1"],
                **evaluate_predictions(current),
            })
            selected.append(current)
    selected_predictions = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    return pd.DataFrame(choices), selected_predictions

def bootstrap_comparisons(predictions, iterations=2000):
    rng = np.random.default_rng(SEED)
    rows = []
    subset = predictions.loc[predictions["model"].isin(MODEL_NAMES)].copy()
    subset["correct"] = subset["prediction"].eq(subset["y"]).astype(int)
    for horizon, group in subset.groupby("horizon"):
        wide = group.pivot(
            index=["fold", "timestamp"], columns=["window", "model"], values="correct"
        )
        if wide.isna().any().any():
            raise ValueError("Every comparison requires aligned OOS predictions.")
        blocks = wide.groupby(level="fold").sum()
        sizes = wide.groupby(level="fold").size().to_numpy()
        draw = rng.integers(0, len(sizes), size=(iterations, len(sizes)))
        totals = sizes[draw].sum(axis=1)
        pairs = [
            ((window, a), (window, b))
            for window in WINDOWS
            for a, b in combinations(MODEL_NAMES, 2)
        ]
        pairs.extend((("expanding", name), ("rolling", name)) for name in MODEL_NAMES)
        for a, b in pairs:
            differences = (blocks[a] - blocks[b]).to_numpy()
            samples = differences[draw].sum(axis=1) / totals
            lower, upper = np.quantile(samples, [.025, .975])
            rows.append({
                "horizon": horizon, "window_a": a[0], "model_a": a[1],
                "window_b": b[0], "model_b": b[1], "n": int(sizes.sum()),
                "blocks": len(sizes), "bootstrap_draws": iterations,
                "accuracy_diff_a_minus_b": differences.sum() / sizes.sum(),
                "ci_95_low": lower, "ci_95_high": upper,
            })
    return pd.DataFrame(rows)