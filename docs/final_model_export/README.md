# Final Model Training and Export

## 1. Purpose

This workflow trains and exports final deployment models using approved configurations selected during hyperparameter tuning.

It extends the existing model export infrastructure while preserving backward compatibility with previously exported models.

The workflow supports five machine learning algorithms:

- Naive Bayes
- Decision Tree
- Random Forest
- XGBoost
- Support Vector Machine

Each algorithm is trained for three prediction horizons: 1, 7, and 30 calendar days, resulting in 15 final deployment models.

## 2. Required Inputs

Before final training, the team must approve:

- The final `selected_configurations.csv` file.
- The final training cutoff.
- The execution environment and package versions.

The selected configuration file must contain the following columns:

| Column | Description |
|---|---|
| candidate_id | Unique candidate identifier |
| model | Machine learning algorithm |
| horizon_days | Prediction horizon |
| feature_set | Selected feature set |
| window_type | Rolling or expanding training window |
| best_params | Selected hyperparameters in JSON format |
| best_cv_ba | Cross-validation balanced accuracy |
| best_cv_auc | Cross-validation ROC AUC |
| n_cv_folds | Number of cross-validation folds |

Exactly one configuration is required for each model-horizon combination.

## 3. Architecture

The implementation reuses existing project components rather than duplicating model training and export logic.

| Component | Responsibility |
|---|---|
| `evaluation_runner.py` | Configuration validation and pipeline construction |
| `feature_set_runner.py` | Feature preparation |
| `runner.py` | Historical data preparation |
| `data_splitter.py` | Horizon-specific target preparation |
| `final_export_runner.py` | Final training and export orchestration |
| `model_export.py` | Serialization, loading, prediction and verification |

The existing model export workflow remains supported.

## 4. Training Protocol

The final deployment workflow creates a fresh pipeline for each approved configuration.

The selected feature set, feature order, hyperparameters, training window and random seed are preserved.

### Rolling Window

Training uses the configured rolling window of 12 calendar months preceding the approved cutoff, subject to the configured historical start date.

### Expanding Window

Training uses eligible observations from the configured historical start date of January 1, 2015, until the approved cutoff.

### Leakage Protection

The following conditions are enforced:

- Decision timestamps must be strictly earlier than the training cutoff.
- Target timestamps must be strictly earlier than the training cutoff.
- Both target classes must be present.
- Preprocessing is fitted exclusively on eligible training observations.
- Historical candles may be used for feature warm-up.
- Hyperparameter tuning is disabled during final training.

The training cutoff is explicitly supplied by the operator. No default deployment cutoff is assumed.

## 5. Evaluation Versus Deployment

Walk-forward evaluation and final deployment serve different purposes.

Walk-forward evaluation trains separate models across historical evaluation blocks to estimate predictive performance.

Final deployment trains one fresh model for each approved model-horizon combination using the approved training window and cutoff.

The final deployment models are not reused walk-forward checkpoints.

If previously evaluated observations are included in final training, those observations must not subsequently be described as independent test data for the resulting deployment models.

## 6. Usage

Run the following commands from the project root with the appropriate virtual environment activated.

### Validate Selected Configurations

```bash
python -m src.feature_experiments.final_export_runner \
    --selected "<selected_configurations.csv>" \
    --check-input
```

This command validates the selected configurations and displays their SHA256 checksum without training any models.

### Train and Export Final Models

Execute only after the selected configurations, cutoff and execution environment have been approved.

```bash
python -m src.feature_experiments.final_export_runner \
    --selected "<selected_configurations.csv>" \
    --cutoff "<approved-cutoff>" \
    --approved-selection-sha256 "<approved-sha256>" \
    --output results/final_models \
    --run
```

Replace the placeholders with the approved values.

The selection checksum protects against accidental changes to the selected configuration file. It does not independently establish team approval.

The output directory must not already exist.

## 7. Exported Artifacts

A successful execution produces:

- 15 fitted Joblib model artifacts.
- 15 corresponding JSON metadata files.
- `model_manifest.csv`.
- `manifest.json`.
- A copy of the validated `selected_configurations.csv`.

Model filenames follow this convention:

```text
1d_naive_bayes.joblib
7d_random_forest.joblib
30d_xgboost.joblib
```

Each artifact contains the complete fitted preprocessing and classification pipeline, ordered feature names, schema version and model metadata.

Temporary staging is used to prevent incomplete model collections from being published under the final output directory.

Existing output directories are rejected to prevent accidental overwriting.

## 8. Metadata and Reproducibility

Model metadata records:

- Candidate identifier and model name.
- Prediction horizon.
- Selected feature set and ordered features.
- Selected hyperparameters.
- Training window and cutoff.
- First and last training decision timestamps.
- Last training target timestamp.
- Training row counts and class distribution.
- Random seed.
- Selection and dataset SHA256 checksums.
- Operating system and architecture.
- Python and package versions.
- Training duration.
- Model signature.

The model manifest additionally records artifact sizes, checksums and serialization verification results.

The selection and dataset checksums are checked again before publishing the completed export.

## 9. Loading and Prediction

Previously exported schema-version-1 artifacts remain supported.

Final deployment artifacts use schema version 2, which supports dynamic feature sets.

The existing `load_model` and `predict_model` functions can be used without retraining.

```python
from src.model_export import load_model, predict_model

artifact = load_model(
    "results/final_models/1d_xgboost.joblib"
)

required_features = artifact["features"]

# feature_frame must contain the required engineered features.
predictions = predict_model(artifact, feature_frame)
```

The prediction function selects the required features in the stored order and rejects missing required features.

Predictions contain binary class predictions, scores and score types.

SVM scores are decision-function values rather than calibrated probabilities. Other supported classifiers provide positive-class probability scores.

Only load trusted Joblib artifacts. Loading serialized Python objects from untrusted sources can execute arbitrary code.

For deployment, use a compatible Python and package environment.

## 10. Export Verification

Every exported pipeline undergoes a serialization round-trip check:

1. Generate predictions and scores using the fitted pipeline.
2. Serialize the complete pipeline.
3. Reload the serialized artifact.
4. Generate predictions and scores again.
5. Verify prediction equality and numerical score consistency.
6. Record artifact size and SHA256 checksum.

The verification uses up to 32 eligible training observations.

This check verifies serialization consistency, not out-of-sample predictive performance.

## 11. Testing

### Targeted Regression Testing

Run the targeted regression suite:

```bash
python -m pytest tests/test_model_export.py \
    tests/test_dynamic_model_export.py \
    tests/test_further_evaluation.py \
    tests/test_final_export_runner.py -q
```

Verified results:

- 55 tests passed.
- 5 subtests passed.
- Runtime: 12.03 seconds.

Test coverage includes:

- Backward compatibility.
- Dynamic feature schemas.
- Rolling and expanding training windows.
- Training cutoff enforcement.
- Target leakage protection.
- Invalid input rejection.
- Selection checksum validation.
- Existing output protection.
- Metadata and manifest generation.
- Joblib serialization.
- Prediction without retraining.
- End-to-end training and export of all 15 model-horizon combinations using synthetic data.

### Project-wide Regression Testing

The broader regression suite was executed in the local macOS environment.

The initial execution encountered missing Streamlit dependencies in two dashboard test modules and four application tests.

The following command excludes only the affected modules and tests:

```bash
python -m pytest tests/ -q \
    --ignore=tests/test_dashboard_part_b.py \
    --ignore=tests/test_dashboard_ui.py \
    --deselect=tests/test_quality_app.py::test_app_home_and_generic_mode \
    --deselect=tests/test_quality_app.py::test_generic_binary_training_and_prediction \
    --deselect=tests/test_quality_app.py::test_part_a_predictions_match_the_published_run \
    --deselect=tests/test_quality_app.py::test_part_a_report
```

Verified results:

- 260 tests passed.
- 60 subtests passed.
- 4 tests deselected.
- 2 dashboard test modules excluded.
- 0 failures in the executed tests.
- Runtime: 37.26 seconds.

The existing Python and ML package environment was preserved to avoid introducing additional reproducibility differences.

No existing tests or dependency requirements were modified.

### Local Testing Environment

| Component | Version |
|---|---|
| Operating system | macOS |
| Architecture | x86_64 |
| Python | 3.11.18 |
| NumPy | 2.4.6 |
| Pandas | 3.1.2 |
| Scikit-learn | 1.9.1 |
| XGBoost | 3.2.0 |
| Joblib | 1.6.0 |

The local testing environment differs from the project's reference environment. Successful local tests do not establish identical numerical results or cross-version serialization compatibility.

## 12. Current Status and Limitations

The final export implementation and targeted regression tests are complete.

The integration test successfully trained, exported, loaded and verified 15 models using synthetic data and default hyperparameters.

Feature preparation was substituted with synthetic prepared features during this integration test. Therefore, the test does not independently verify the complete real-market-data preparation workflow.

The broader regression suite completed successfully after excluding tests affected by the missing Streamlit dependency.

Full regression verification, including the excluded dashboard and application tests, remains pending in the project's reference environment.

Final production training and real-data export verification remain pending approval of the selected configurations, training cutoff and execution environment.

The synthetic artifacts are test outputs and must not be treated as final deployment models.

## 13. Related Documentation

The XGBoost reproducibility analysis is available in [docs/reproducibility/README.md](../reproducibility/README.md).

The verified XGBoost results are recommended on the basis of successful reproduction of the original validation reference, rather than higher tuning scores.

No additional hyperparameter tuning was performed as part of the final model export implementation.