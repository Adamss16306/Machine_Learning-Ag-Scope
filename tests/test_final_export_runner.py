
from unittest.mock import patch

import pandas as pd
import pytest

from src.feature_experiments.final_export_runner import (
    deployment_config,
    select_training_rows,
    run_final_export,
    file_sha256,
)


CUTOFF = pd.Timestamp("2026-12-01", tz="UTC")


def make_frame():
    decisions = pd.date_range(
        "2024-01-01",
        "2026-12-05",
        freq="D",
        tz="UTC",
    )

    return pd.DataFrame({
        "decision_time": decisions,
        "target_time": decisions + pd.Timedelta(days=7),
        "y": [i % 2 for i in range(len(decisions))],
    })


def test_deployment_config():
    config, cutoff = deployment_config(CUTOFF)

    assert cutoff == CUTOFF
    assert config["active_phase"] == "final_deployment"

    assert (
        pd.Timestamp(
            config["experiments"]["final_deployment"]["end_date"]
        ) == CUTOFF
    )

    assert config["training"]["hyperparameter_tuning"] is False


@pytest.mark.parametrize(
    "window_type",
    ["rolling", "expanding"],
)
def test_training_cutoff(window_type):
    config, cutoff = deployment_config(CUTOFF)

    frame = make_frame()

    train, start = select_training_rows(
        frame, config, cutoff, window_type
    )

    assert not train.empty
    assert (train["decision_time"] >= start).all()
    assert (train["decision_time"] < cutoff).all()
    assert (train["target_time"] < cutoff).all()
    assert set(train["y"]) == {0, 1}

    assert not (
        train["target_time"] == cutoff
    ).any()


def test_rolling_window():
    config, cutoff = deployment_config(CUTOFF)

    train, start = select_training_rows(
        make_frame(), config, cutoff, "rolling"
    )

    assert start == pd.Timestamp(
        "2025-12-01", tz="UTC"
    )

    assert train["decision_time"].min() == start


def test_expanding_window():
    config, cutoff = deployment_config(CUTOFF)

    train, start = select_training_rows(
        make_frame(), config, cutoff, "expanding"
    )

    assert start == pd.Timestamp(
        "2015-01-01", tz="UTC"
    )

    assert train["decision_time"].min() == pd.Timestamp(
        "2024-01-01", tz="UTC"
    )


def test_invalid_window():
    config, cutoff = deployment_config(CUTOFF)

    with pytest.raises(ValueError, match="Unknown window"):
        select_training_rows(
            make_frame(), config, cutoff, "invalid"
        )


def test_empty_training_data():
    config, cutoff = deployment_config(CUTOFF)

    frame = make_frame().iloc[0:0]

    with pytest.raises(ValueError, match="No eligible"):
        select_training_rows(
            frame, config, cutoff, "rolling"
        )


def test_single_class_rejected():
    config, cutoff = deployment_config(CUTOFF)

    frame = make_frame()
    frame["y"] = 1

    with pytest.raises(ValueError, match="both classes"):
        select_training_rows(
            frame, config, cutoff, "rolling"
        )


def test_invalid_cutoff():
    with pytest.raises(ValueError):
        deployment_config("2010-01-01")


def test_config_isolation():
    from src.feature_experiments.runner import load_config

    original = load_config()

    deployment_config(CUTOFF)

    assert load_config() == original


def test_existing_output_rejected(tmp_path):
    output = tmp_path / "models"
    output.mkdir()

    with pytest.raises(FileExistsError):
        run_final_export(
            selected_path=tmp_path / "selected.csv",
            cutoff=CUTOFF,
            output_dir=output,
            approved_selection_sha256="invalid",
        )


def test_unapproved_selection_rejected(tmp_path):
    selected = tmp_path / "selected.csv"
    selected.write_text("candidate_id\nexample\n")

    output = tmp_path / "models"

    with patch(
        "src.feature_experiments.final_export_runner."
        "make_selected_pipeline"
    ) as make_pipeline:

        with pytest.raises(ValueError, match="SHA256"):
            run_final_export(
                selected_path=selected,
                cutoff=CUTOFF,
                output_dir=output,
                approved_selection_sha256="incorrect",
            )

        make_pipeline.assert_not_called()

    assert not output.exists()


def test_selection_hash_changes(tmp_path):
    selected = tmp_path / "selected.csv"

    selected.write_text("original")
    original_hash = file_sha256(selected)

    selected.write_text("modified")
    modified_hash = file_sha256(selected)

    assert original_hash != modified_hash

def test_full_final_export(tmp_path, monkeypatch):
    import json
    import numpy as np

    from sklearn.pipeline import Pipeline
    from src.model_export import load_model, predict_model
    from src.feature_experiments import final_export_runner as runner
    from src.feature_experiments.feature_set_runner import (
        load_feature_sets,
    )

    from src.feature_experiments.validation_runner import (
        FEATURE_SETS,
    )

    config = runner.load_config()
    feature_sets = load_feature_sets()
    names = list(FEATURE_SETS)

    candidates = []

    for model_index, model in enumerate(config["models"]):
        for horizon in config["targets"]["horizons"]:
            candidates.append({
                "candidate_id": f"{model}_{horizon}d",
                "model": model,
                "horizon_days": horizon,
                "feature_set": names[model_index % len(names)],
                "window_type": (
                    "rolling" if horizon == 7 else "expanding"
                ),
                "best_params": "{}",
                "best_cv_ba": 0.53,
                "best_cv_auc": 0.54,
                "n_cv_folds": 35 if horizon == 30 else 36,
            })

    selected_path = tmp_path / "selected_configurations.csv"

    pd.DataFrame(candidates).to_csv(
        selected_path, index=False
    )

    raw_path = tmp_path / "synthetic_data.csv"
    raw_path.write_text("synthetic test data\n")

    config["data"]["path"] = str(raw_path)

    monkeypatch.setattr(
        runner,
        "load_config",
        lambda: config,
    )

    decisions = pd.date_range(
        "2025-01-01",
        "2026-12-05",
        freq="D",
        tz="UTC",
    )

    rng = np.random.default_rng(42)

    all_features = list(dict.fromkeys(
        feature
        for settings in feature_sets.values()
        for feature in settings["features"]
    ))

    data = pd.DataFrame({
        "decision_time": decisions,
    })

    for feature in all_features:
        data[feature] = rng.normal(size=len(data))

    for horizon in config["targets"]["horizons"]:
        data[f"target_time_{horizon}"] = (
            decisions + pd.Timedelta(days=horizon)
        )

        data[f"label_{horizon}"] = (
            np.arange(len(data)) % 2
        )

    def fake_prepare_feature_set(config, features):
        assert isinstance(features, list)
        assert features

        assert any(
            features == settings["features"]
            for settings in feature_sets.values()
        )

        base_columns = [
            column for column in data.columns
            if column not in all_features
        ]

        return data.loc[:, base_columns + features].copy()

    monkeypatch.setattr(
        runner,
        "prepare_feature_set",
        fake_prepare_feature_set,
    )

    output = tmp_path / "final_models"

    result = run_final_export(
        selected_path=selected_path,
        cutoff=CUTOFF,
        output_dir=output,
        approved_selection_sha256=file_sha256(selected_path),
    )

    assert len(result) == 15
    assert result["status"].eq("verified").all()
    assert result["predictions_match"].all()
    assert result["scores_match"].all()

    assert len(list(output.glob("*.joblib"))) == 15

    manifest = json.loads(
        (output / "manifest.json").read_text()
    )

    assert manifest["status"] == "completed"
    assert manifest["planned_models"] == 15
    assert manifest["completed_models"] == 15
    assert manifest["train_only_preprocessing"] is True
    assert manifest["hyperparameter_tuning"] is False
    assert manifest["retrained_for_deployment"] is True

    model_manifest = pd.read_csv(
        output / "model_manifest.csv"
    )

    assert len(model_manifest) == 15

    assert not model_manifest.duplicated(
        ["model", "horizon_days"]
    ).any()

    with patch.object(
        Pipeline,
        "fit",
        side_effect=AssertionError("Unexpected retraining"),
    ):
        for candidate in candidates:
            model = candidate["model"]
            horizon = candidate["horizon_days"]

            path = output / f"{horizon}d_{model}.joblib"

            artifact = load_model(path)
            metadata = artifact["metadata"]

            expected_features = feature_sets[
                candidate["feature_set"]
            ]["features"]

            assert artifact["schema_version"] == 2
            assert artifact["features"] == expected_features

            assert metadata["candidate_id"] == (
                candidate["candidate_id"]
            )

            assert metadata["model_name"] == model
            assert metadata["horizon_days"] == horizon

            assert pd.Timestamp(
                metadata["last_training_target"]
            ) < CUTOFF

            assert pd.Timestamp(
                metadata["last_training_decision"]
            ) < CUTOFF

            assert metadata["best_params"] == {}
            assert metadata["environment"]["packages"]

            predictions = predict_model(
                artifact,
                data.loc[:, expected_features].tail(10),
            )

            assert len(predictions) == 10
            assert predictions["prediction"].isin([0, 1]).all()
            assert np.isfinite(predictions["score"]).all()

            row = model_manifest.loc[
                (model_manifest["model"] == model)
                & (model_manifest["horizon_days"] == horizon)
            ].iloc[0]

            assert row["sha256"] == file_sha256(path)
            assert int(row["bytes"]) == path.stat().st_size

        from dashboard.final_models import (
            load_final_models,
            predict_final_model,
        )

        loaded_manifest, artifacts = load_final_models(
            directory=output,
            selection_path=selected_path,
        )

        assert loaded_manifest == manifest
        assert len(artifacts) == 15

        timestamps = pd.date_range(
            "2025-01-01",
            periods=1500,
            freq="4h",
            tz="UTC",
        )

        close = 30 + np.cumsum(
            rng.normal(0, 0.03, len(timestamps))
        )

        bars = pd.DataFrame({
            "timestamp": timestamps,
            "open": close - 0.01,
            "high": close + 0.05,
            "low": close - 0.05,
            "close": close,
            "volume": rng.integers(
                100, 1000, len(timestamps)
            ),
        })

        for (model, horizon), artifact in artifacts.items():
            prepared, predictions = predict_final_model(
                artifact,
                bars,
                as_of=timestamps[-1] + pd.Timedelta(hours=4),
            )

            assert len(prepared) == len(predictions)
            assert not predictions.empty

            features = artifact["features"]

            assert [
                column for column in prepared.columns
                if column in features
            ] == features

            assert predictions["prediction"].isin([0, 1]).all()
            assert np.isfinite(predictions["score"]).all()

            if model != "svm":
                assert predictions["score"].between(0, 1).all()

            print(
                f"Dashboard inference verified: "
                f"{model} / {horizon}d / "
                f"{len(features)} features"
            )

        import pytest

        first_path = next(output.glob("*.joblib"))
        original_bytes = first_path.read_bytes()

        try:
            first_path.write_bytes(
                original_bytes + b"corrupted"
            )

            with pytest.raises(
                ValueError, match="Checksum mismatch"
            ):
                load_final_models(output, selected_path)

            first_path.unlink()

            with pytest.raises(
                FileNotFoundError, match="Missing model"
            ):
                load_final_models(output, selected_path)

        finally:
            first_path.write_bytes(original_bytes)

        print("Checksum and missing artifact tests passed.")
