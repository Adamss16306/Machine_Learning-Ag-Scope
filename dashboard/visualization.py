import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import RocCurveDisplay
from dashboard import HORIZONS, N_JOBS, OUT, SEED
from dashboard.data_loader import read_clean, read_features, save_table
from dashboard.data_splitter import course_split
from dashboard.feature_engineering import FEATURES, build_features
from dashboard.target_engineering import add_targets, horizon_frame
EDA_DIR = OUT

def finish(fig, name):
    fig.tight_layout()
    fig.savefig(EDA_DIR / f"eda_{name}", dpi=150, bbox_inches="tight")
    plt.close(fig)

def run_eda():
    EDA_DIR.mkdir(parents=True, exist_ok=True)
    bars = read_clean()
    analysis = bars.set_index("timestamp").copy()
    analysis["log_return"] = np.log(analysis["close"]).diff()
    analysis["year"] = analysis.index.year
    ret = analysis["log_return"]
    save_table(bars.describe(include="all").rename_axis("statistic").reset_index(),
               EDA_DIR / "eda_describe.csv")
    save_table(
        pd.DataFrame({
            "column": bars.columns,
            "dtype": bars.dtypes.astype(str).to_numpy(),
            "missing": bars.isna().sum().to_numpy(),
        }),
        EDA_DIR / "eda_schema.csv",
    )

    balances = []
    samples = {"Clean bars": bars, "After feature warm-up": build_features(bars)}
    for sample, frame in samples.items():
        labeled = add_targets(frame, bars)
        for horizon in HORIZONS:
            valid = labeled.dropna(subset=[f"label_{horizon}"])
            yr = valid["timestamp"].dt.year
            for year, group in [("All", valid), *list(valid.groupby(yr))]:
                y = group[f"label_{horizon}"]
                balances.append({
                    "sample": sample, "horizon": horizon, "year": year,
                    "n": len(y), "up": int(y.sum()), "down": int(len(y) - y.sum()),
                    "up_share": y.mean(),
                })
    balance = pd.DataFrame(balances)
    save_table(balance, EDA_DIR / "eda_class_balance.csv", preview=100)
    by_year = balance.loc[
        balance["year"].ne("All") & balance["sample"].eq("After feature warm-up")
    ]
    fig, ax = plt.subplots(figsize=(10, 4))
    for horizon, rows in by_year.groupby("horizon"):
        ax.plot(rows["year"].astype(int), rows["up_share"], marker="o", label=f"{horizon}d")
    ax.axhline(0.5, color="gray", linestyle="--")
    ax.set(title="Annual class balance", xlabel="UTC year", ylabel="Up share")
    ax.legend()
    finish(fig, "class_balance.png")

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    analysis["close"].plot(ax=axes[0], ylabel="XAGUSD close")
    ret.plot(ax=axes[1], ylabel="Log return", linewidth=0.5)
    analysis["volume"].plot(ax=axes[2], ylabel="Volume", linewidth=0.6)
    axes[0].set_title("Price, returns and volume over time")
    finish(fig, "time_series.png")

    yearly = analysis.groupby("year").agg(
        bars=("close", "size"), return_std=("log_return", "std"),
        median_volume=("volume", "median"), p95_volume=("volume", lambda x: x.quantile(.95)),
        zero_volume_share=("volume", lambda x: x.dropna().eq(0).mean()),
    )
    save_table(yearly.reset_index(), EDA_DIR / "eda_yearly_volatility_volume.csv")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes[0, 0].hist(ret.dropna(), bins=100)
    axes[0, 0].set(title="Return distribution", xlabel="Log return", ylabel="Count")
    yearly["return_std"].plot.bar(ax=axes[0, 1], title="Annual volatility", ylabel="Per-bar standard deviation")
    yearly[["median_volume", "p95_volume"]].plot(ax=axes[1, 0], title="Annual volume quantiles", ylabel="Volume")
    yearly["zero_volume_share"].plot.bar(ax=axes[1, 1], title="Zero-volume share", ylabel="Share of observed volume")
    finish(fig, "distribution_and_annual.png")

    acf = pd.DataFrame({
        "lag": np.arange(1, 61),
        "log_return": [ret.autocorr(lag=i) for i in range(1, 61)],
        "absolute_log_return": [ret.abs().autocorr(lag=i) for i in range(1, 61)],
    })
    save_table(acf, EDA_DIR / "eda_autocorrelation.csv")
    fig, ax = plt.subplots(figsize=(10, 4))
    acf.plot(x="lag", ax=ax, title="Return and absolute-return autocorrelation")
    ax.set(xlabel="Lag in observed bars", ylabel="Autocorrelation")
    finish(fig, "autocorrelation.png")

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for row, (key, groups) in enumerate([
        ("hour", analysis.index.hour), ("day_of_week", analysis.index.day_of_week),
    ]):
        stats = analysis.groupby(groups).agg(
            n=("close", "size"), mean_return=("log_return", "mean"),
            median_volume=("volume", "median"),
        ).rename_axis(key)
        save_table(stats.reset_index(), EDA_DIR / f"eda_seasonality_{key}.csv")
        stats["mean_return"].plot.bar(ax=axes[row, 0], title=f"Mean return by UTC {key}")
        stats["median_volume"].plot.bar(ax=axes[row, 1], title=f"Median volume by UTC {key}")
    finish(fig, "seasonality.png")

    rolling = ret.rolling(36, min_periods=36).std()
    regimes = [("2020 COVID", 2020, 2020), ("2022 rate hikes", 2022, 2022),
               ("2025–2026 high-volatility period", 2025, 2026)]
    fig, axes = plt.subplots(len(regimes), 2, figsize=(12, 9))
    summaries = []
    for row, (title, first, last) in enumerate(regimes):
        use = (analysis.index.year >= first) & (analysis.index.year <= last)
        analysis.loc[use, "close"].plot(ax=axes[row, 0], title=f"{title}: close")
        rolling.loc[use].plot(ax=axes[row, 1], title=f"{title}: 36-bar volatility")
        summaries.append({
            "regime": title, "n": int(use.sum()), "return_std": ret.loc[use].std(),
            "median_rolling_volatility": rolling.loc[use].median(),
        })
    save_table(pd.DataFrame(summaries), EDA_DIR / "eda_regimes.csv")
    finish(fig, "regimes.png")

    # Compare raw OHLCV and derived return correlations without imputing data.
    corr = analysis[["open", "high", "low", "close", "volume", "log_return"]].corr()
    save_table(corr.rename_axis("variable").reset_index(), EDA_DIR / "eda_correlation.csv")
    fig, ax = plt.subplots(figsize=(8, 6))
    import seaborn as sns
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap="vlag", ax=ax)
    ax.set_title("Pearson correlation (clean OHLCV and log returns)")
    finish(fig, "correlation.png")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].boxplot(ret.dropna(), showfliers=True)
    axes[0].set(title="Log-return outliers", ylabel="Log return")
    axes[1].boxplot(analysis["volume"].dropna(), showfliers=True)
    axes[1].set(title="Volume outliers", ylabel="Volume")
    finish(fig, "boxplots.png")

def plot_part_a(table, predictions, horizon, folder):
    shown = table.loc[table["cv_mean_test_f1"].notna()].set_index("model")
    columns = ["cv_mean_test_accuracy", "accuracy", "cv_mean_test_f1", "f1"]
    fig, ax = plt.subplots(figsize=(10, 5))
    shown[columns].rename(columns={
        "cv_mean_test_accuracy": "CV accuracy", "accuracy": "Test accuracy",
        "cv_mean_test_f1": "CV F1", "f1": "Test F1",
    }).plot.bar(ax=ax, rot=20)
    ax.set(title=f"Chronological evaluation: {horizon}-day horizon", ylabel="Score", ylim=(0, 1))
    fig.tight_layout()
    fig.savefig(folder / f"comparison_{horizon}d.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 6))
    if predictions["y"].nunique() == 2:
        for model, group in predictions.groupby("model", sort=False):
            RocCurveDisplay.from_predictions(
                group["y"], group["probability"], name=model, ax=ax
            )
        ax.plot([0, 1], [0, 1], color="gray", linestyle="--")
    else:
        ax.text(.5, .5, "ROC AUC requires both classes", ha="center")
    ax.set(title=f"Part A test ROC: {horizon}-day horizon")
    fig.tight_layout()
    fig.savefig(folder / f"roc_{horizon}d.png", dpi=150)
    plt.close(fig)

TREE_NAMES = {"DecisionTree", "RandomForest", "XGBoost"}

def feature_importance(bundle, X, y, n_jobs=N_JOBS):
    pipe = bundle["pipeline"]
    model = pipe.named_steps["model"]
    if bundle["model"] in TREE_NAMES:
        prep = pipe.named_steps["prep"]
        outputs = pd.Series(model.feature_importances_)
        rows = []
        for name, transformer, columns in prep.transformers_:
            if name == "remainder" or not len(columns):
                continue
            start = prep.output_indices_[name].start
            widths = (
                [len(cats) for cats in transformer.named_steps["encode"].categories_]
                if name == "categorical" else [1] * len(columns)
            )
            for column, width in zip(columns, widths):
                score = outputs.iloc[start:start + width].sum()
                rows.append((column, score, np.nan, "built-in"))
                start += width
    else:
        importance = permutation_importance(
            pipe, X.loc[:, bundle["features"]], y, scoring="f1",
            n_repeats=5, random_state=SEED, n_jobs=n_jobs,
        )
        rows = list(zip(
            bundle["features"], importance.importances_mean, importance.importances_std,
            ["test permutation F1"] * len(bundle["features"]),
        ))
    return (
        pd.DataFrame(rows, columns=["feature", "importance", "std", "method"])
        .sort_values("importance", ascending=False, kind="stable")
        .reset_index(drop=True)
    )

def importance_plot(table, title):
    shown = table.head(20).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 6))
    error = shown["std"].to_numpy() if shown["std"].notna().all() else None
    ax.barh(shown["feature"], shown["importance"], xerr=error)
    ax.set(title=title, xlabel="Importance")
    fig.tight_layout()
    return fig

def run_importance():
    from dashboard.experiments import latest_run
    run = latest_run("part_a")
    folder = run / "importance"
    folder.mkdir(exist_ok=True)
    winners = pd.read_csv(run / "best_by_cv.csv")
    features = read_features()
    rows = []
    for winner in winners.itertuples():
        h, name = int(winner.horizon), winner.model
        bundle = joblib.load(run / "checkpoints" / f"{h}d_{name}.joblib")["bundle"]
        _, test, _ = course_split(horizon_frame(features, h))
        table = feature_importance(bundle, test[FEATURES], test["y"])
        rows.append(table.assign(horizon=h, model=name))
        fig = importance_plot(table, f"{name}: {h}-day horizon")
        fig.savefig(folder / f"importance_{h}d.png", dpi=150)
        plt.close(fig)
    save_table(pd.concat(rows, ignore_index=True), folder / "feature_importance.csv", preview=100)
