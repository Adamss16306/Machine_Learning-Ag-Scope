# Final Integration and Deployment Guide

## Integration branch

Branch: osama-final-integration

Integrated components:
- Final Model Export
- Further Evaluation
- Combined Tuning Analysis
- Streamlit Dashboard
- Dynamic Feature Sets
- OANDA market data integration

The original branches and develop were preserved.

## Approved configurations

Source commit: d4f9dd9
Total configurations: 15
Models: Naive Bayes, Decision Tree, Random Forest, XGBoost, SVM
Prediction horizons: 1, 7 and 30 days

No approved configurations were changed.
No additional hyperparameter tuning was performed.

Proposed training cutoff:
2026-12-01T00:00:00Z

## Reference environment

Run production training in the reference environment:

- Python 3.12.10
- scikit-learn 1.10.0
- XGBoost 3.4.1
- NumPy 2.5.5
- Pandas 3.1.2
- Joblib 1.6.0

Install the repository requirements in a compatible environment.

## Validate approved configurations

Run from the repository root:

```bash
python -m src.feature_experiments.final_export_runner \
  --selected results/summary/hyperparameter_tuning/combined/selected_configurations.csv \
  --check-input
```

Expected configuration count: 15.

Approved selection SHA256 observed locally:

b203423a47fe4f0c735496476456c6e40caa58eb57a30e7f9063ee7ab4c6dac2

Preserve the original CSV bytes. Check line-ending differences
if the hash differs across operating systems.

## Final model training and export

Confirm the cutoff and selection hash before execution.
Run only in the reference environment:

```bash
python -m src.feature_experiments.final_export_runner \
  --selected results/summary/hyperparameter_tuning/combined/selected_configurations.csv \
  --run \
  --cutoff 2026-12-01T00:00:00Z \
  --output results/final_models \
  --approved-selection-sha256 b203423a47fe4f0c735496476456c6e40caa58eb57a30e7f9063ee7ab4c6dac2
```

The output directory must not already exist.

Expected output:
- 15 verified Joblib model artifacts
- Model metadata
- model_manifest.csv
- manifest.json
- Selected configuration snapshot

Training uses the approved configurations without additional tuning.

## Further Evaluation

Place the completed evaluation outputs in:

results/summary/feature_experiments/further_evaluation/selected_run/

If the evaluation has not been completed, run it in the
reference environment using the approved configurations:

```bash
python -m src.feature_experiments.evaluation_runner \
  --selected results/summary/hyperparameter_tuning/combined/selected_configurations.csv \
  --run \
  --output results/summary/feature_experiments/further_evaluation/selected_run
```

Do not overwrite existing completed evaluation results.

## Dashboard

Start the application:

```bash
python -m streamlit run app.py
```

New dashboard sections:
- Final Deployment Models
- Further Evaluation
- Combined Tuning Analysis

Final deployment inference supports repository data,
uploaded H4 OHLCV CSV files and OANDA market data.

The dashboard validates artifact checksums, configuration
provenance, metadata and ordered feature schemas.

Inference does not fit or tune models.
SVM decision scores are margins, not probabilities.

Historical or stale observations are explicitly identified.
OANDA requests 1000 candles to support feature warmup.
Live-feed differences and limited history may affect predictions.

Only load trusted Joblib artifacts.
Do not commit credentials or API tokens.

## Local verification

Completed:
- Approved configuration preservation: 15/15
- Targeted regression tests: 55 passed, 5 subtests passed
- Real-data feature parity: 3/3 feature sets
- Synthetic model export: 15/15
- Synthetic dashboard inference: 15/15
- Artifact checksum and missing-file detection
- Three new dashboard view smoke tests
- Combined tuning CSV loading

Baseline comparison:
- Baseline: 12 passed, 3 failed
- Integration: 12 passed, 3 failed
- No additional failures observed in this comparison

The three existing failures involve incompatible serialized
legacy models and the local scikit-learn version.

## Remaining acceptance checks

- Confirm the proposed training cutoff.
- Complete real-data training-row preflight.
- Export the 15 actual models in the reference environment.
- Provide completed Further Evaluation artifacts.
- Run the complete test suite in the reference environment.
- Verify populated dashboard views using actual artifacts.
- Verify live OANDA updates and inference.
- Review and approve integration before merging into develop.

Synthetic tests establish integration behavior, not actual
model performance or cross-environment compatibility.

The local dashboard test environment temporarily shares
packages with the original virtual environment via a .pth file.
It is not the production reference environment.

No actual final deployment models were trained locally.

## Final integration update

Merged completed Further Evaluation from c6b520f
and Final Model Export from 808e53a.

Verified:
- 15 approved configurations preserved.
- 520 completed evaluation fits.
- 69,165 historical predictions.
- All 15 final model artifact checksums and sizes.
- Training cutoff: 2026-12-01T00:00:00Z.
- Cross-platform LF/CRLF selection hash validation.
- Published evaluation tables and plots integrated.
- Final Deployment Models is the default dashboard view.
- All three new dashboard view smoke tests completed.

No actual model training, tuning or metric recalculation
was performed during integration.

The local environment cannot deserialize the actual models
because of the scikit-learn version mismatch (1.9.1 vs 1.10.0).
The dashboard reports this incompatibility gracefully.

Actual model loading, prediction verification, live OANDA
testing and final acceptance remain required in the
reference environment.

Legacy experiment reports remain available separately.
