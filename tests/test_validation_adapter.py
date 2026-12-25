"""A full, synthetic runner tree exercises the CLI without fitting models."""

import json
from shutil import copytree

import numpy as np
import pandas as pd
import pytest
import yaml

from src.evaluation import evaluate_predictions
from src.validation_analysis.__main__ import export_reports, main
from src.validation_analysis.adapter import (
    FEATURES, ROOT, _check_baseline_table, _read, runner_reports, split_calendar,
)
from src.validation_analysis.inputs import WINDOWS, validated_rows


def write_baselines(folder, signal):
    signal.to_csv(folder / "baseline_predictions.csv", index=False)
    for monthly, filename in [(True, "baseline_metrics.csv"), (False, "baseline_summary.csv")]:
        keys = ["model", "horizon_days", "window_type"]
        if monthly:
            keys += ["block_id", "test_start", "test_end"]
        rows = [
            {**dict(zip(keys, key)), **evaluate_predictions(group)}
            for key, group in signal.groupby(keys)
        ]
        table = pd.DataFrame(rows)
        if monthly:
            table["train_start"] = (
                pd.to_datetime(table.test_start) - pd.DateOffset(months=12)
                if signal.window_type.iloc[0] == "rolling" else "2015-01-01"
            )
        else:
            table["prediction_up_rate"] = 1.0
        table.to_csv(folder / filename, index=False)


@pytest.fixture(scope="module")
def example(tmp_path_factory):
    root = tmp_path_factory.mktemp("runner")
    # Two decisions each month, including a later candle that would leak without a cutoff.
    starts = pd.date_range("2021-01-01", periods=37, freq="MS", tz="UTC")
    closes = starts.repeat(2) + pd.to_timedelta([0, 4] * len(starts), unit="h")
    price = np.resize([10, 12, 11, 11], len(closes))
    candles = root / "candles.csv"
    pd.DataFrame({
        "timestamp": (closes - pd.Timedelta(hours=4)).as_unit("ms").asi8,
        "open": price, "close": price, "low": price, "high": price, "volume": 1,
    }).to_csv(candles, index=False)
    # Last month must contain observations for short horizons, but none for 30 days.
    extra = pd.read_csv(candles)
    row = extra.iloc[[-3]].copy()
    row["timestamp"] += 14 * 86400000
    pd.concat([extra, row]).sort_values("timestamp").to_csv(candles, index=False)

    calendar, plan = split_calendar(candles)
    assert plan.empty_blocks == ((30, "2023-12"),)
    assert calendar.target_time.max() < pd.Timestamp("2024-01-01", tz="UTC")
    first = calendar.loc[calendar.horizon_days == 1].iloc[0]
    assert first.target_time == starts[1] and first.y_true == 1
    dates = calendar.decision_time
    calendar["block_id"] = (dates.dt.year - 2021) * 12 + dates.dt.month
    calendar["test_start"] = dates.dt.strftime("%Y-%m-01")
    calendar["test_end"] = pd.to_datetime(calendar.test_start) + pd.offsets.MonthBegin()
    for window in WINDOWS:
        folder = root / window
        folder.mkdir()
        signal = calendar.assign(window_type=window, model="always_up", score_type="binary_signal",
                                 y_pred=1, score=1.0)
        write_baselines(folder, signal)
        config = yaml.safe_load((ROOT / "configs/feature_experiments.yaml").read_text())
        config["splitting"]["window_types"] = [window]
        config["training"]["train_only_preprocessing"] = True
        for name, features in FEATURES.items():
            target = folder / "feature_sets" / name
            target.mkdir(parents=True)
            y = calendar.y_true if window == "expanding" else 1 - calendar.y_true
            rows = pd.concat([
                calendar.assign(feature_set=name, window_type=window, model=model, y_pred=y,
                                score=y.astype(float), score_type="probability")
                for model in plan.models
            ])
            rows.sample(frac=1, random_state=42).to_csv(target / "predictions.csv", index=False)
            metadata = {
                "config": config, "feature_set": name, "features": features,
                "feature_count": len(features), "window_type": window,
                "prediction_count": len(rows), "completed_fits": 535,
                "skipped_blocks": [{"horizon_days": 30, "month": "2023-12"}],
            }
            (target / "manifest.json").write_text(json.dumps(metadata))
    return root


@pytest.fixture
def tree(example, tmp_path_factory):
    # Keep the temporary path short enough for Windows and the longest feature name.
    return copytree(example, tmp_path_factory.mktemp("v"), dirs_exist_ok=True)


def test_cli_exports_all_aggregates_without_touching_inputs(tree, monkeypatch):
    import src.validation_analysis.__main__ as cli

    raw = tree / "rolling/baseline_predictions.csv"
    before = raw.read_bytes()
    monkeypatch.setattr(cli, "RESULTS", tree)
    monkeypatch.setattr(cli, "CANDLES", tree / "candles.csv")
    main([])
    assert raw.read_bytes() == before
    assert "model" in pd.read_csv(raw).columns
    dest = tree / "analysis"
    assert {p.stem for p in dest.iterdir()} == {
        "overall", "model_horizon", "by_model", "by_horizon", "configurations",
        "window_comparison", "yearly", "yearly_overall", "stability", "vs_baselines",
        "yearly_vs_baselines", "tuning_candidates", "monthly_coverage",
    }
    for path in dest.iterdir():
        assert "decision_time" not in pd.read_csv(path).columns
    ranks = pd.read_csv(dest / "configurations.csv")
    assert len(ranks) == 90
    assert ranks.query("window_type == 'expanding'")["rank"].eq(1).all()
    assert ranks.query("window_type == 'rolling'")["rank"].eq(2).all()
    assert pd.read_csv(dest / "window_comparison.csv").ba_change_pp.eq(100).all()
    assert pd.read_csv(dest / "monthly_coverage.csv").empty_block.sum() == 1
    assert pd.read_csv(dest / "vs_baselines.csv").baseline.eq("always_up").all()
    with pytest.raises(SystemExit) as error:
        main([])
    assert error.value.code == 2


@pytest.mark.parametrize(("field", "bad", "reason"), [
    ("completed_fits", 540, "completed_fits"),
    ("prediction_count", 0, "prediction_count"),
    ("features", ["wrong"], "features"),
    ("skipped_blocks", [], "skipped_blocks"),
    ("window_type", "rolling", "window_type"),
    ("config.project.random_state", 7, "random_state"),
    ("config.training.hyperparameter_tuning", True, "hyperparameter_tuning"),
    ("config.training.train_only_preprocessing", False, "train_only_preprocessing"),
    ("config.splitting.purge_overlapping_labels", False, "purge_overlapping_labels"),
    ("config.experiments.validation.end_date", "2025-01-01", "end_date"),
    ("config.models", ["svm"], "model list"),
    ("config.targets.horizons", [7], "horizon list"),
])
def test_manifest_checks_precede_ranking(tree, field, bad, reason):
    path = tree / "expanding/feature_sets/compact/manifest.json"
    meta = parent = json.loads(path.read_text())
    *keys, last = field.split(".")
    for key in keys:
        parent = parent[key]
    parent[last] = bad
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match=reason):
        runner_reports(tree, tree / "candles.csv")
    assert not (tree / "analysis").exists()


def test_missing_manifests_and_raw_data_are_reported_together(tree, capsys):
    (tree / "rolling/feature_sets/compact/manifest.json").unlink()
    (tree / "expanding/baseline_predictions.csv").unlink()
    with pytest.raises(SystemExit) as error:
        main(["--root", str(tree), "--candles", str(tree / "candles.csv")])
    message = capsys.readouterr().err
    assert error.value.code == 2 and "manifest.json" in message and "baseline_predictions" in message
    assert not (tree / "analysis").exists()


def test_calendar_detects_equal_length_shared_misalignment(example):
    expected, plan = split_calendar(example / "candles.csv")
    signals, models = [], []
    for window in WINDOWS:
        signals.append(_read(example / window / "baseline_predictions.csv", window))
        for name in plan.feature_sets:
            path = example / window / "feature_sets" / name / "predictions.csv"
            models.append(_read(path, window, feature_set=name))
    p, b = pd.concat(models, ignore_index=True), pd.concat(signals, ignore_index=True)
    for frame in (p, b):
        frame.loc[frame.block_id.eq(1), "y_true"] = 1 - frame.loc[frame.block_id.eq(1), "y_true"]
    with pytest.raises(ValueError, match="Unmatched"):
        validated_rows(p, b, plan, expected_rows=expected)


def test_wrong_path_metadata_and_stale_baseline_summary(example):
    path = example / "rolling/baseline_predictions.csv"
    with pytest.raises(ValueError, match="window_type"):
        _read(path, "expanding")
    predictions = _read(path, "rolling")
    summary = _read(path.with_name("baseline_summary.csv"), "rolling")
    summary.loc[0, "n_rows"] += 1
    with pytest.raises(ValueError, match="n_rows"):
        _check_baseline_table(predictions, summary, False)


def test_rolling_length_and_declarations_cannot_be_omitted(tree):
    path = tree / "rolling/feature_sets/compact/manifest.json"
    meta = json.loads(path.read_text())
    meta["config"]["splitting"]["rolling_months"] = 24
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="rolling_months"):
        runner_reports(tree, tree / "candles.csv")
    meta["config"]["splitting"]["rolling_months"] = 12
    del meta["config"]["training"]["train_only_preprocessing"]
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="train_only_preprocessing"):
        runner_reports(tree, tree / "candles.csv")


def test_missing_block_metadata_is_not_inferred_from_file_path(tree):
    path = tree / "expanding/feature_sets/compact/predictions.csv"
    pd.read_csv(path).drop(columns="block_id").to_csv(path, index=False)
    with pytest.raises(ValueError, match="block_id"):
        _read(path, "expanding", feature_set="compact")


def test_later_candles_cannot_change_the_calendar(example, tmp_path):
    source = example / "candles.csv"
    expected, plan = split_calendar(source)
    bars = pd.read_csv(source)
    close = pd.to_datetime(bars.timestamp, unit="ms", utc=True) + pd.Timedelta(hours=4)
    earlier = bars.loc[close < pd.Timestamp("2024-01-01", tz="UTC")]
    assert len(earlier) < len(bars)
    path = tmp_path / "truncated.csv"
    earlier.to_csv(path, index=False)
    actual, truncated_plan = split_calendar(path)
    assert truncated_plan == plan
    pd.testing.assert_frame_equal(expected, actual)


def test_failed_export_leaves_no_partial_reports(tmp_path):
    class Broken:
        def to_csv(self, *args, **kwargs):
            raise OSError("disk full")

    dest = tmp_path / "reports"
    with pytest.raises(OSError, match="disk full"):
        export_reports({"first": pd.DataFrame({"a": [1]}), "second": Broken()}, dest)
    assert not dest.exists()
