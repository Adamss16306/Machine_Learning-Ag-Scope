
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from sklearn.pipeline import Pipeline

from src.models import make_pipeline
from src.preprocessing import make_preprocessor
from src.model_export import (
    export_pipeline,
    load_model,
    predict_model,
)


MODEL_NAMES = [
    "naive_bayes",
    "decision_tree",
    "random_forest",
    "xgboost",
    "svm",
]

FEATURE_SETS = [
    ["rsi_31", "simple_return_93"],
    ["volatility_133", "candle_body_1", "simple_return_133"],
]


def make_checkpoint(model_name, features):
    rng = np.random.default_rng(42)

    X = pd.DataFrame(
        rng.normal(size=(80, len(features))),
        columns=features,
    )

    y = np.tile([0, 1], 40)

    pipeline = make_pipeline(
        model_name,
        random_state=42,
    )

    pipeline.set_params(
        prep=make_preprocessor(features, [])
    )

    pipeline.fit(X, y)

    metadata = {
        "model_name": model_name,
        "horizon_days": 7,
        "signature": "dynamic-feature-test",
    }

    checkpoint = {
        **metadata,
        "schema_version": 2,
        "features": list(features),
        "pipeline": pipeline,
    }

    return checkpoint, metadata, X


@pytest.mark.parametrize("model_name", MODEL_NAMES)
@pytest.mark.parametrize("features", FEATURE_SETS)
def test_dynamic_export_round_trip(
    tmp_path, model_name, features
):
    checkpoint, metadata, X = make_checkpoint(
        model_name, features
    )

    path = tmp_path / f"{model_name}.joblib"

    expected = checkpoint["pipeline"].predict(X)

    with patch.object(
        Pipeline,
        "fit",
        side_effect=AssertionError("Unexpected retraining"),
    ):
        result = export_pipeline(
            checkpoint,
            path,
            X,
            metadata,
        )

        artifact = load_model(path)
        predictions = predict_model(artifact, X)

        reordered = X.loc[:, features[::-1]].copy()
        reordered["unused_column"] = 123

        reordered_predictions = predict_model(
            artifact, reordered
        )

    assert artifact["schema_version"] == 2
    assert artifact["features"] == features
    assert path.is_file()
    assert path.stat().st_size > 0

    assert result["predictions_match"]
    assert result["scores_match"]

    np.testing.assert_array_equal(
        predictions["prediction"], expected
    )

    pd.testing.assert_frame_equal(
        predictions, reordered_predictions
    )

    expected_score_type = (
        "decision_function"
        if model_name == "svm"
        else "probability"
    )

    assert predictions["score_type"].eq(
        expected_score_type
    ).all()


def test_missing_dynamic_feature(tmp_path):
    features = FEATURE_SETS[0]

    checkpoint, metadata, X = make_checkpoint(
        "decision_tree", features
    )

    path = tmp_path / "model.joblib"

    export_pipeline(checkpoint, path, X, metadata)
    artifact = load_model(path)

    with pytest.raises(ValueError, match="Missing input features"):
        predict_model(
            artifact,
            X.drop(columns=[features[0]]),
        )


@pytest.mark.parametrize(
    "invalid_features",
    [
        [],
        ["rsi_31", "rsi_31"],
        ["rsi_31", ""],
        ["rsi_31", 123],
        ["simple_return_93", "rsi_31"],
    ],
)
def test_invalid_dynamic_schema(
    invalid_features,
):
    checkpoint, metadata, X = make_checkpoint(
        "decision_tree", FEATURE_SETS[0]
    )

    artifact = {
        "schema_version": 2,
        "features": invalid_features,
        "pipeline": checkpoint["pipeline"],
        "metadata": metadata,
    }

    with pytest.raises(ValueError):
        predict_model(artifact, X)


def test_legacy_schema_rejects_dynamic_features(tmp_path):
    checkpoint, metadata, X = make_checkpoint(
        "decision_tree", FEATURE_SETS[0]
    )

    checkpoint["schema_version"] = 1

    path = tmp_path / "invalid.joblib"

    with pytest.raises(ValueError):
        export_pipeline(
            checkpoint,
            path,
            X,
            metadata,
        )

    assert not path.exists()
