"""Save confusion matrices and ROC curves from prediction tables."""

from math import ceil
from pathlib import Path
from numbers import Integral

import numpy as np
import pandas as pd

from sklearn.base import clone
from src.data_splitter import expanding_cv
from src.feature_engineering import FEATURES, NUMERIC, CATEGORICAL

import matplotlib.pyplot as plt

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    f1_score,
)


DISPLAY_NAMES = {
    "naive_bayes": "Naive Bayes",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "svm": "SVM",
    "always_up": "Always UP",
    "train_majority": "Training majority",
    "previous_period": "Previous-period direction",
}


def save_evaluation_plots(predictions, output_dir):
    """Save a confusion-matrix grid and ROC figure per horizon."""

    if predictions.empty:
        raise ValueError("Prediction table is empty.")

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = []

    for horizon, frame in predictions.groupby(
        "horizon_days", sort=True
    ):
        groups = list(
            frame.groupby("model", sort=False)
        )

        columns = min(3, len(groups))
        rows = ceil(len(groups) / columns)

        fig, axes = plt.subplots(
            rows,
            columns,
            figsize=(5 * columns, 4 * rows),
            squeeze=False,
        )

        for ax, (name, group) in zip(
            axes.ravel(), groups
        ):
            matrix = confusion_matrix(
                group["y_true"],
                group["y_pred"],
                labels=[0, 1],
            )

            ConfusionMatrixDisplay(
                matrix,
                display_labels=["NON-UP", "UP"],
            ).plot(
                ax=ax,
                cmap="Blues",
                colorbar=False,
            )

            ax.set_title(
                DISPLAY_NAMES.get(name, name)
            )

        for ax in axes.ravel()[len(groups):]:
            ax.set_visible(False)

        fig.suptitle(
            f"{int(horizon)}-day horizon: confusion matrices"
        )

        fig.tight_layout(rect=(0, 0, 1, 0.96))

        path = output_dir / (
            f"confusion_{int(horizon)}d.png"
        )

        fig.savefig(
            path, dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        paths.append(path)

        fig, ax = plt.subplots(figsize=(8, 6))
        plotted = False

        for name, group in groups:
            if group["y_true"].nunique() != 2:
                continue

            fpr, tpr, _ = roc_curve(
                group["y_true"],
                group["score"],
            )

            auc = roc_auc_score(
                group["y_true"],
                group["score"],
            )

            label = DISPLAY_NAMES.get(name, name)

            ax.plot(
                fpr,
                tpr,
                label=f"{label} (AUC={auc:.3f})",
            )

            plotted = True

        ax.plot(
            [0, 1],
            [0, 1],
            "--",
            color="gray",
            label="Random reference",
        )

        if not plotted:
            ax.text(
                0.5,
                0.5,
                "ROC undefined: only one actual class",
                ha="center",
            )

        ax.set(
            title=f"{int(horizon)}-day horizon: ROC curves",
            xlabel="False positive rate",
            ylabel="True positive rate",
            xlim=(0, 1),
            ylim=(0, 1.02),
        )

        ax.legend(
            loc="lower right", fontsize=8
        )
        ax.grid(alpha=0.2)

        fig.tight_layout()

        path = output_dir / (
            f"roc_{int(horizon)}d.png"
        )

        fig.savefig(
            path, dpi=150, bbox_inches="tight"
        )
        plt.close(fig)
        paths.append(path)

    return paths

def select_cv_winners(summary):
    """Select each horizon's winner using training CV scores."""
    required = {
        "horizon_days",
        "model",
        "model_order",
        "cv_mean_f1",
        "cv_mean_accuracy",
    }

    if summary.empty or not required.issubset(summary.columns):
        raise ValueError(
            "The CV summary is empty or missing required columns."
        )

    if summary.duplicated(["horizon_days", "model"]).any():
        raise ValueError("Duplicate model/horizon rows in the CV summary.")

    scores = summary[
        ["cv_mean_f1", "cv_mean_accuracy"]
    ].to_numpy(dtype=float)

    if not np.isfinite(scores).all() or (
        (scores < 0) | (scores > 1)
    ).any():
        raise ValueError("CV scores must be between 0 and 1.")

    ranked = summary.sort_values(
        [
            "horizon_days",
            "cv_mean_f1",
            "cv_mean_accuracy",
            "model_order",
        ],
        ascending=[True, False, False, True],
        kind="stable",
    )

    return (
        ranked.groupby("horizon_days", sort=False)
        .head(1)
        .reset_index(drop=True)
    )


def builtin_importance(pipeline):
    """Return tree importance for original and encoded features."""
    prep = pipeline.named_steps["prep"]
    model = pipeline.named_steps["model"]

    weights = np.asarray(
        model.feature_importances_,
        dtype=float,
    )
    encoded_names = prep.get_feature_names_out()

    if len(weights) != len(encoded_names):
        raise ValueError(
            "Encoded feature names do not match model importances."
        )

    owners = []

    for name in encoded_names:
        matches = [
            feature
            for feature in NUMERIC
            if name == f"numeric__{feature}"
        ]

        matches += [
            feature
            for feature in CATEGORICAL
            if name.startswith(f"categorical__{feature}_")
        ]

        if len(matches) != 1:
            raise ValueError(f"Cannot map encoded feature: {name}")

        owners.append(matches[0])

    encoded = pd.DataFrame({
        "encoded_feature": encoded_names,
        "feature": owners,
        "importance": weights,
    })

    # Combine one-hot columns under their original feature.
    table = (
        encoded.groupby("feature")["importance"]
        .sum()
        .reindex(FEATURES, fill_value=0)
        .rename("importance_mean")
        .reset_index()
    )

    table["importance_std"] = np.nan
    table["n_scores"] = 1
    table["method"] = "builtin_impurity"

    table = table.sort_values(
        "importance_mean",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    return table, encoded


def _block_order(length, block_size, rng):
    """Shuffle blocks while keeping the order inside each block."""
    if (
        isinstance(block_size, bool)
        or not isinstance(block_size, Integral)
        or block_size < 1
    ):
        raise ValueError("block_size must be a positive integer.")

    blocks = [
        np.arange(start, min(start + block_size, length))
        for start in range(0, length, block_size)
    ]

    if len(blocks) < 2:
        raise ValueError(
            "Validation needs at least two blocks; reduce block_size."
        )

    order = rng.permutation(len(blocks))

    # Avoid leaving every block in its original position.
    if np.array_equal(order, np.arange(len(blocks))):
        order = np.roll(order, 1)

    return np.concatenate([blocks[index] for index in order])


def cv_block_importance(
    pipeline,
    train,
    *,
    n_splits=5,
    n_repeats=5,
    block_size=5,
    random_state=42,
    verbose=True,
):
    """Measure validation F1 drops within purged training CV folds."""
    if (
        isinstance(n_repeats, bool)
        or not isinstance(n_repeats, Integral)
        or n_repeats < 1
    ):
        raise ValueError("n_repeats must be a positive integer.")

    details = []
    fold_scores = []

    for fold, (tr, va) in enumerate(
        expanding_cv(train, n_splits),
        start=1,
    ):
        # Refit a fresh copy using this fold's training rows.
        model = clone(pipeline)
        model.fit(
            train.iloc[tr][FEATURES],
            train.iloc[tr]["y"],
        )

        X = train.iloc[va][FEATURES].copy()
        y = train.iloc[va]["y"].to_numpy()

        baseline = float(
            f1_score(y, model.predict(X), zero_division=0)
        )

        fold_scores.append({
            "fold": fold,
            "train_rows": len(tr),
            "validation_rows": len(va),
            "baseline_f1": baseline,
        })

        rng = np.random.default_rng(random_state + fold)

        # Use the same permutations for every feature in this fold.
        orders = [
            _block_order(len(X), block_size, rng)
            for _ in range(n_repeats)
        ]

        for feature in FEATURES:
            values = X[feature].to_numpy()

            for repeat, order in enumerate(orders, start=1):
                changed = X.copy()
                changed[feature] = values[order]

                score = float(
                    f1_score(
                        y,
                        model.predict(changed),
                        zero_division=0,
                    )
                )

                details.append({
                    "fold": fold,
                    "feature": feature,
                    "repeat": repeat,
                    "baseline_f1": baseline,
                    "permuted_f1": score,
                    "importance": baseline - score,
                })

        if verbose:
            print(
                f"Importance fold {fold}/{n_splits} completed.",
                flush=True,
            )

    details = pd.DataFrame(details)

    table = (
        details.groupby("feature", sort=False)
        .agg(
            importance_mean=("importance", "mean"),
            importance_std=(
                "importance",
                lambda values: np.std(values, ddof=0),
            ),
            n_scores=("importance", "size"),
        )
        .reset_index()
    )

    table["method"] = "blocked_permutation_cv_f1"

    table = table.sort_values(
        "importance_mean",
        ascending=False,
        kind="stable",
    ).reset_index(drop=True)

    return table, details, pd.DataFrame(fold_scores)

def save_importance_plot(table, path, horizon, name):
    """Save one chart with all original features."""
    ordered = table.sort_values("importance_mean", kind="stable")

    permutation = (
        ordered["method"].iloc[0] == "blocked_permutation_cv_f1"
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    ax.barh(
        ordered["feature"],
        ordered["importance_mean"],
        xerr=ordered["importance_std"] if permutation else None,
        color=np.where(
            ordered["importance_mean"] >= 0,
            "steelblue",
            "darkorange",
        ),
        capsize=3,
    )

    ax.axvline(0, color="black", linewidth=0.8)

    ax.set_title(
        f"{horizon}-day | {DISPLAY_NAMES.get(name, name)}"
    )

    ax.set_xlabel(
        "Mean validation F1 drop (bars: standard deviation)"
        if permutation
        else "Training impurity importance (one-hot columns summed)"
    )

    fig.tight_layout()

    try:
        fig.savefig(path, dpi=160)
    finally:
        plt.close(fig)


def run_feature_importance(
    config,
    features_path,
    part_a_dir,
    output_dir,
):
    """Explain frozen CV winners without evaluating the final test."""
    import json
    import joblib

    from src.data_splitter import (
        horizon_frame,
        chronological_split,
    )
    from src.experiments import _read_features
    from src.models import parameter_grid
    from src.training import _signature

    part_a_dir = Path(part_a_dir).resolve()
    output_dir = Path(output_dir).resolve()

    if (
        output_dir == part_a_dir
        or output_dir.is_relative_to(part_a_dir)
    ):
        raise ValueError(
            "Importance results need a separate output directory."
        )

    run_id = (
        (part_a_dir / "latest.txt")
        .read_text(encoding="utf-8")
        .strip()
    )

    if (
        len(run_id) != 20
        or any(c not in "0123456789abcdef" for c in run_id)
    ):
        raise ValueError("Invalid Part A run identifier.")

    source = part_a_dir / run_id

    manifest = json.loads(
        (source / "manifest.json").read_text(encoding="utf-8")
    )

    if manifest["run_id"] != run_id:
        raise ValueError(
            "The Part A manifest does not match latest.txt."
        )

    # Reuse the settings recorded when Part A was run.
    original = manifest["config"]
    settings = original["part_a"]
    horizons = original["targets"]["horizons"]
    seed = original["project"]["random_state"]
    options = config["feature_importance"]

    for key in ("n_repeats", "block_size"):
        value = options[key]

        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < 1
        ):
            raise ValueError(f"{key} must be a positive integer.")

    summary = pd.read_csv(source / "cv_summary.csv")
    winners = select_cv_winners(summary)
    frozen = pd.read_csv(source / "selected_by_cv.csv")

    columns = [
        "horizon_days",
        "model",
        "signature",
        "checkpoint",
    ]

    def selection(frame):
        return (
            frame[columns]
            .sort_values("horizon_days")
            .reset_index(drop=True)
        )

    if not selection(winners).equals(selection(frozen)):
        raise ValueError(
            "CV winners differ from the frozen Part A selection."
        )

    if set(winners["horizon_days"]) != set(horizons):
        raise ValueError(
            "The CV winners do not cover the configured horizons."
        )

    data = _read_features(features_path, horizons)
    ready = []

    # Check all checkpoints before starting the importance calculations.
    for row in winners.itertuples(index=False):
        horizon = int(row.horizon_days)
        name = row.model

        if manifest["selected_models"][str(horizon)] != name:
            raise ValueError(
                "The selected model differs from the Part A manifest."
            )

        frame = horizon_frame(data, horizon)

        train, _, _ = chronological_split(
            frame,
            settings["train_fraction"],
        )

        signature = _signature(
            name,
            train,
            horizon,
            settings["cv_folds"],
            seed,
            settings["n_jobs"],
            parameter_grid(name),
        )

        if signature != row.signature:
            raise ValueError(
                f"{horizon}d: training data, code, settings, or "
                "environment differ from the saved Part A run."
            )

        checkpoint = (part_a_dir / row.checkpoint).resolve()

        if not checkpoint.is_relative_to(part_a_dir):
            raise ValueError(
                "Checkpoint path must stay inside the Part A directory."
            )

        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"Missing checkpoint: {checkpoint}"
            )

        bundle = joblib.load(checkpoint)

        if (
            bundle["signature"] != signature
            or bundle["model_name"] != name
            or bundle["horizon_days"] != horizon
            or list(bundle["features"]) != list(FEATURES)
        ):
            raise ValueError(
                f"{horizon}d: checkpoint metadata does not match."
            )

        ready.append((row, train, bundle["pipeline"]))

    report = output_dir / run_id
    report.mkdir(parents=True, exist_ok=True)

    combined = []
    methods = {}

    for row, train, pipeline in ready:
        horizon = int(row.horizon_days)
        name = row.model
        prefix = f"{horizon}d_{name}"

        print(
            f"\nFeature importance | {horizon}d | {name}",
            flush=True,
        )

        if hasattr(
            pipeline.named_steps["model"],
            "feature_importances_",
        ):
            table, details = builtin_importance(pipeline)
            detail_name = f"{prefix}_encoded.csv"

        else:
            table, details, folds = cv_block_importance(
                pipeline,
                train,
                n_splits=settings["cv_folds"],
                n_repeats=options["n_repeats"],
                block_size=options["block_size"],
                random_state=seed,
            )

            # The unshuffled validation scores should reproduce Part A.
            if not np.isclose(
                folds["baseline_f1"].mean(),
                row.cv_mean_f1,
                rtol=1e-8,
                atol=1e-10,
            ):
                raise ValueError(
                    "Recreated validation F1 differs from saved CV F1."
                )

            folds.to_csv(
                report / f"{prefix}_cv_baselines.csv",
                index=False,
            )

            detail_name = f"{prefix}_permutations.csv"

        table.insert(0, "model", name)
        table.insert(0, "horizon_days", horizon)
        table.insert(0, "part_a_run_id", run_id)

        table.to_csv(
            report / f"{prefix}_importance.csv",
            index=False,
        )

        details.to_csv(
            report / detail_name,
            index=False,
        )

        save_importance_plot(
            table,
            report / f"{prefix}_importance.png",
            horizon,
            name,
        )

        combined.append(table)
        methods[str(horizon)] = table["method"].iloc[0]

        print(
            table[["feature", "importance_mean"]]
            .head(5)
            .to_string(index=False)
        )

    combined = pd.concat(combined, ignore_index=True)

    combined.to_csv(
        report / "feature_importance.csv",
        index=False,
    )

    winners.to_csv(
        report / "selected_by_cv.csv",
        index=False,
    )

    metadata = {
        "part_a_run_id": run_id,
        "methods": methods,
        "permutation_settings": {
            "cv_folds": settings["cv_folds"],
            "n_repeats": options["n_repeats"],
            "block_size_observed_rows": options["block_size"],
            "random_state": seed,
            "scoring": "f1",
        },
        "test_evaluated": False,
        "completed_at_utc": (
            pd.Timestamp.now(tz="UTC").isoformat()
        ),
        "notes": [
            "Native tree importance uses the fitted training model.",
            "Permutation refits the selected settings within purged training CV.",
            "Permutation standard deviation describes fold/repeat variation.",
            "The two methods have different units and are not directly comparable.",
            "Importance describes model reliance, not causal effects.",
        ],
    }

    (report / "manifest.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    (output_dir / "latest.txt").write_text(
        run_id,
        encoding="utf-8",
    )

    print(
        f"\nImportance results saved to: {report}",
        flush=True,
    )

    return {
        "output_dir": report,
        "importance": combined,
    }