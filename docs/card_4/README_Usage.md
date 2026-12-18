# Loading and Using Exported Models

Part of **Card 4: Saving models with joblib**.

## Environment

Use the Python and package versions recorded in the export manifest.
Joblib files are not guaranteed to work across different dependency versions.

Only load trusted joblib files.

## Load and Predict

Run this code from the project root:

```python
import pandas as pd

from main import load_config, project_path
from src.model_export import load_model, predict_model

config = load_config()

root = project_path(config["model_export"]["output_path"])
run_id = (root / "latest.txt").read_text().strip()

artifact = load_model(
    root / run_id / "1d_svm.joblib"
)

data = pd.read_csv(
    project_path(config["data"]["features_path"]),
    dtype={"hour": str, "day_of_week": str},
)

predictions = predict_model(artifact, data.tail(5))

print(predictions)
```

Loading and prediction do not call `fit`.

## Input Requirements

The input must contain the 18 prepared project features.

- Raw OHLCV candles must go through feature preparation first.
- `hour` and `day_of_week` must use string values.
- Extra columns, including labels and timestamps, are excluded from predictors.
- Missing required columns and empty inputs raise errors.
- Preprocessing uses the fitted transformations stored in the pipeline.

## Prediction Output

| Column | Meaning |
| --- | --- |
| `prediction` | `1` for up; `0` for down or unchanged |
| `score` | Positive-class probability or SVM decision score |
| `score_type` | `probability` or `decision_function` |

SVM decision scores are not probabilities.

## Bundle Contents

```python
pipeline = artifact["pipeline"]
features = artifact["features"]
metadata = artifact["metadata"]
importance = artifact["feature_importance"]
```

Metadata includes the model identity, horizon, source run, training signature,
selected parameters, CV scores, original test metrics, training period,
and environment versions.

Saved test metrics describe the original Part A evaluation.
They do not measure performance on newly supplied rows.

## Saving Behavior

Each bundle is written to a temporary file, loaded, and checked before
replacing the destination file.

A failed serialization or prediction comparison preserves an existing
destination bundle.

Re-running the export command replaces exports for the same Part A run.
Source checkpoints and original result files remain unchanged.