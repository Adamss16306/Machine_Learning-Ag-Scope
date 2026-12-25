# Rolling and expanding validation

Expanding led on average, but the preferred window changed with the model and horizon.

Expanding averaged 51.569% balanced accuracy (BA) and Rolling averaged 50.869%. The difference was 0.701 percentage points before rounding. Expanding led in 30 of 45 matched comparisons.

Across the 15 model and horizon pairs, Expanding held first place in eight and Rolling in seven. Nine first-ranked configurations exceeded 50% BA in all three decision years.

The strongest 30-day result was Naive Bayes with Forward and Expanding (57.784% BA). It predicted UP on 33.05% of observations, compared with an actual UP rate of 48.91%. It identified 935 of 2,280 UP cases and missed 1,345. Its DOWN recall was 74.56%.

The 30-day Naive Bayes alternative with Backward and Expanding scored 57.651% BA. Its minimum annual BA was slightly higher (54.38% versus 54.18%). The 0.133-point pooled gap alone does not establish a reliable difference.

Compact uses the original six inputs. Forward adds simple_return_133. Backward removes volume_relative_31 from Forward. BA is balanced accuracy. Figures marked pp are percentage points.

## First-ranked configuration at each horizon

| Days | Model | Feature set · window | BA | ROC AUC | 2021 | 2022 | 2023 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Random Forest | Compact · Rolling | 52.07% | 0.5259 | 53.55% | 52.37% | 50.46% |
| 7 | SVM | Compact · Rolling | 53.75% | 0.5572 | 50.40% | 54.44% | 56.99% |
| 30 | Naive Bayes | Forward · Expanding | 57.78% | 0.5838 | 54.18% | 59.58% | 59.07% |

## Window comparison

| Days | Rolling BA | Expanding BA | Change (pp) | Expanding wins |
| --- | --- | --- | --- | --- |
| 1 | 50.59% | 51.17% | +0.571 | 9/15 |
| 7 | 51.09% | 51.04% | -0.049 | 10/15 |
| 30 | 50.92% | 52.50% | +1.581 | 11/15 |

## Feature sets and windows

| Rank | Feature set · window | BA | ROC AUC | Accuracy | BA 2021 | BA 2022 | BA 2023 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Forward · Expanding | 51.685% | 0.5222 | 51.72% | 52.55% | 49.76% | 53.52% |
| 2 | Compact · Expanding | 51.518% | 0.5184 | 51.56% | 52.18% | 50.26% | 53.03% |
| 3 | Backward · Expanding | 51.505% | 0.5218 | 51.54% | 52.78% | 49.30% | 53.13% |
| 4 | Compact · Rolling | 51.217% | 0.5174 | 51.23% | 50.05% | 51.87% | 53.17% |
| 5 | Forward · Rolling | 50.733% | 0.5127 | 50.73% | 51.00% | 50.16% | 52.37% |
| 6 | Backward · Rolling | 50.656% | 0.5116 | 50.65% | 50.63% | 50.10% | 52.57% |

## Two candidates per model and horizon

| Days | Model | First | BA | Second | BA |
| --- | --- | --- | --- | --- | --- |
| 1 | Naive Bayes | Forward · Rolling | 50.77% | Backward · Rolling | 50.71% |
| 1 | Decision Tree | Backward · Expanding | 51.87% | Forward · Expanding | 51.55% |
| 1 | Random Forest | Compact · Rolling | 52.07% | Compact · Expanding | 51.69% |
| 1 | SVM | Compact · Expanding | 52.05% | Compact · Rolling | 51.12% |
| 1 | XGBoost | Compact · Rolling | 51.71% | Backward · Expanding | 51.66% |
| 7 | Naive Bayes | Forward · Expanding | 51.22% | Backward · Expanding | 51.22% |
| 7 | Decision Tree | Compact · Expanding | 51.57% | Compact · Rolling | 50.52% |
| 7 | Random Forest | Compact · Expanding | 52.48% | Compact · Rolling | 51.90% |
| 7 | SVM | Compact · Rolling | 53.75% | Forward · Rolling | 52.67% |
| 7 | XGBoost | Compact · Rolling | 52.83% | Forward · Expanding | 51.88% |
| 30 | Naive Bayes | Forward · Expanding | 57.78% | Backward · Expanding | 57.65% |
| 30 | Decision Tree | Backward · Rolling | 53.21% | Forward · Rolling | 52.64% |
| 30 | Random Forest | Forward · Expanding | 52.25% | Backward · Expanding | 51.68% |
| 30 | SVM | Compact · Rolling | 51.80% | Compact · Expanding | 51.71% |
| 30 | XGBoost | Forward · Expanding | 53.95% | Backward · Expanding | 53.76% |

## Verification and interpretation

Validation covers decisions in 2021–2023 UTC, with targets strictly before 2024. Rolling uses 12 months of training history. Expanding starts in January 2015. Both use monthly tests, strict label purging, train-only preprocessing and seed 42. No model was retrained or tuned during this comparison.

Both calendars matched exactly. Independent H4 reconstruction confirmed 14,215 decision–horizon observations per model and feature set in each window. Each window covered 107 of 108 scheduled blocks. December 2023 had no eligible 30-day target. Six runs reported 3,210 fits and 426,450 model predictions in total, excluding baseline rows.

All eight manifests, the baseline summaries, both schedules and all six prediction sets were checked. Independent rescoring verified confusion counts, pooled and yearly metrics, and ROC AUC using average ranks for ties. Each window had 10 single-class horizon-month blocks. Their monthly BA and AUC remain undefined. Their predictions still contribute to pooled metrics.

Each configuration pools its decisions first. Overall feature-set scores average the 15 model and horizon pairs equally. Window means average 45 configurations each. Annual BA uses the decision year. Window differences are Expanding minus Rolling. The matching Always UP baseline scored 50% pooled BA. Positive UP bias means too many UP predictions relative to the observed rate.

Ranks use full-precision BA, then ROC AUC. The shortlist retains the first two ranks within each model and horizon. This validation comparison is for team review. It neither estimates final-test performance nor establishes statistical significance. No final configuration has been selected.

## Files

The 13 CSVs in this directory are the unmodified outputs of `python -m src.validation_analysis` at `de15018`. [Candidate details](tuning_candidates.csv) include the matched baseline, confusion counts and yearly variation. [Configurations](configurations.csv) covers all 90 runs at model and horizon level. [Window comparison](window_comparison.csv) holds the 45 paired differences. CSV rates are fractions unless marked in percentage points. Raw predictions are excluded.
