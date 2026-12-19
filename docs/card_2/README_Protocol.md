# Card 2 — Training and Validation Protocol

## Dataset Preparation

Part A uses the processed dataset from Card 1:

```text
data/processed/xagusd_h4_features.csv
```

It contains 19,028 rows after the 36-bar feature warm-up.

Each horizon is prepared separately. Rows with unknown outcomes for that
horizon are excluded without assigning them class 0.

The predictor list contains 16 numerical and 2 categorical features.
Labels, outcome timestamps, and other metadata are excluded from predictors.

## Chronological Split

The oldest approximately 70% of eligible rows form the training candidates.
The latest 30% form the final test set.

Training rows are then purged using:

```text
training target_time < first test decision_time
```

| Horizon | Retained Training | Purged | Test Rows | Test Start — UTC |
| --- | --- | --- | --- | --- |
| 1 day | 13,309 | 6 | 5,707 | 2023-05-10 04:00 |
| 7 days | 13,267 | 31 | 5,700 | 2023-05-05 12:00 |
| 30 days | 13,095 | 130 | 5,668 | 2023-04-19 16:00 |

Purging reduces the retained training proportion below 70%.
Horizon-specific label availability also changes the split dates.

## Cross-Validation

Five expanding folds are generated within retained training data.

- Training precedes validation chronologically.
- Training history expands across folds.
- Overlapping training labels are purged at every validation boundary.
- Fold partitions use observation counts, not fixed calendar durations.
- The same fold boundaries are used across algorithms for a given horizon.

## Preprocessing

Every estimator is wrapped in a fitted pipeline:

- Numerical features: median imputation, then standard scaling.
- Calendar features: constant-value imputation, then one-hot encoding.
- Unseen categorical values are ignored by the encoder.

These transformations are fitted separately on each fold's training rows.
After tuning, a fresh selected pipeline is fitted on all retained training rows.

## Search Spaces

| Model | Candidates per Horizon |
| --- | --- |
| Gaussian Naive Bayes | 3 |
| Decision Tree | 12 |
| Random Forest | 8 |
| XGBoost | 8 |
| SVM | 6 |

Across three horizons, the experiment evaluated 111 candidate combinations
through 555 CV fits, followed by 15 final training fits.

The random seed was 42. Grid search used two parallel workers;
Random Forest and XGBoost used one worker internally.

## Selection Rule

Candidate parameters are ranked by:

1. Highest mean validation F1 for class UP.
2. Highest mean validation accuracy.
3. Original candidate order.

One model per horizon is then selected among the five algorithms using
mean CV F1, followed by CV accuracy and configured model order.

All selections are frozen before final-test prediction.
The baselines are comparison references, not candidates in this model selection.

## Baselines

| Baseline | Definition |
| --- | --- |
| Always UP | Predict class 1 for every row |
| Training majority | Predict the most common training class; ties give class 1 |
| Previous-period direction | Compare the current close with the last available close at or before one horizon in the past |

The previous-period baseline falls back to training majority when historical
context is unavailable. Its signal does not use future prices or test labels.

## Evaluation

Final metrics include accuracy, UP precision, UP recall, UP F1,
balanced accuracy, ROC-AUC, and confusion-matrix counts.

SVM uses decision-function scores for ROC.
The other models use class-1 probability estimates.
Baseline scores are binary signals.

Part A uses the `part_a` configuration section.
The older `splitting` section is not used by this protocol.