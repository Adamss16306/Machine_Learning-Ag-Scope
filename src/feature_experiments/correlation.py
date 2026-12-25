
"""Analyze correlations between screened feature variants."""

from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.feature_experiments.runner import (
    ROOT,
    load_config,
    prepare_data,
)


CORRELATION_THRESHOLD = 0.90


def build_feature_matrix(config):
    """Build all feature variants using screening data only."""

    screening = config["experiments"]["screening"]

    start = pd.to_datetime(screening["start_date"], utc=True)
    end = pd.to_datetime(screening["end_date"], utc=True)

    columns = {}

    for experiment_id, settings in config["feature_experiments"].items():

        feature_name = settings["feature"]
        warmup = settings["warmup_bars"]

        for period in settings["periods"]:

            column = f"{feature_name}_{period}"

            print(f"\nBuilding {experiment_id}: {column}")

            data = prepare_data(
                config,
                return_period=period,
                feature_name=feature_name,
                warmup_bars=warmup,
            )

            data = data.loc[
                (data["decision_time"] >= start)
                & (data["decision_time"] < end)
            ]

            series = data.set_index("decision_time")[column]

            if series.empty or not series.index.is_unique:
                raise ValueError(f"Invalid observations for {column}.")

            if not np.isfinite(series).all():
                raise ValueError(f"Non-finite values in {column}.")

            if column in columns:
                raise ValueError(f"Duplicate feature: {column}.")

            if columns:
                reference = next(iter(columns.values())).index

                if not series.index.equals(reference):
                    raise ValueError(
                        f"Timestamp alignment mismatch: {column}"
                    )

            columns[column] = series

    matrix = pd.DataFrame(columns)

    if matrix.empty:
        raise ValueError("Feature matrix is empty.")

    constant = matrix.columns[matrix.nunique() <= 1].tolist()

    if constant:
        raise ValueError(f"Constant features: {constant}")

    return matrix


def find_high_correlations(pearson, spearman):
    """Identify strongly correlated feature pairs."""

    rows = []

    for first, second in combinations(pearson.columns, 2):

        p = pearson.loc[first, second]
        s = spearman.loc[first, second]

        if (
            abs(p) >= CORRELATION_THRESHOLD
            or abs(s) >= CORRELATION_THRESHOLD
        ):
            rows.append({
                "feature_1": first,
                "feature_2": second,
                "pearson": p,
                "spearman": s,
                "abs_pearson": abs(p),
                "abs_spearman": abs(s),
                "max_abs_correlation": max(abs(p), abs(s)),
            })

    columns = [
        "feature_1",
        "feature_2",
        "pearson",
        "spearman",
        "abs_pearson",
        "abs_spearman",
        "max_abs_correlation",
    ]

    return pd.DataFrame(rows, columns=columns).sort_values(
        "max_abs_correlation",
        ascending=False,
    ).reset_index(drop=True)


def save_heatmap(matrix, title, path):
    """Save a correlation heatmap."""

    fig, ax = plt.subplots(figsize=(20, 18))

    sns.heatmap(
        matrix,
        ax=ax,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        annot=False,
        xticklabels=True,
        yticklabels=True,
        cbar_kws={"label": "Correlation"},
    )

    ax.set_title(title, fontsize=18)
    ax.tick_params(axis="both", labelsize=8)

    plt.setp(ax.get_xticklabels(), rotation=90)
    plt.setp(ax.get_yticklabels(), rotation=0)

    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    config = load_config()

    output_dir = (
        ROOT
        / config["results"]["path"]
        / "correlation"
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== FEATURE CORRELATION ANALYSIS =====")

    matrix = build_feature_matrix(config)

    pearson = matrix.corr(method="pearson")
    spearman = matrix.corr(method="spearman")

    if (
        not np.isfinite(pearson.to_numpy()).all()
        or not np.isfinite(spearman.to_numpy()).all()
    ):
        raise ValueError("Invalid correlation values.")

    high_pairs = find_high_correlations(pearson, spearman)

    pearson.to_csv(output_dir / "pearson_correlation.csv")
    spearman.to_csv(output_dir / "spearman_correlation.csv")

    high_pairs.to_csv(
        output_dir / "high_correlation_pairs.csv",
        index=False,
    )

    save_heatmap(
        pearson,
        "Pearson Feature Correlation — Screening Period",
        output_dir / "pearson_heatmap.png",
    )

    save_heatmap(
        spearman,
        "Spearman Feature Correlation — Screening Period",
        output_dir / "spearman_heatmap.png",
    )

    n_features = matrix.shape[1]
    total_pairs = n_features * (n_features - 1) // 2

    print("\n===== CORRELATION SUMMARY =====")
    print("Observations:", len(matrix))
    print("Feature variants:", n_features)
    print("Total feature pairs:", total_pairs)
    print("First decision time:", matrix.index.min())
    print("Last decision time:", matrix.index.max())
    print("Correlation threshold:", CORRELATION_THRESHOLD)
    print("High correlation pairs:", len(high_pairs))

    print("\n===== TOP 20 CORRELATED PAIRS =====")
    print(high_pairs.head(20).to_string(index=False))

    print("\nResults saved to:", output_dir)
    print("Correlation analysis completed successfully.")


if __name__ == "__main__":
    main()
