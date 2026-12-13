# Card 2 — Results

Results from run:

```text
842c6a9f24f50293b106
```

Sources: `cv_summary.csv` and `comparison.csv`.

## CV-Selected Models

F1 refers to the positive class, UP.
The reported standard deviation describes variation across validation folds;
it is not a confidence interval.

| Horizon | Selected Model | CV F1 Mean ± SD | Test F1 | Test ROC-AUC |
| --- | --- | --- | --- | --- |
| 1 day | SVM | 0.6064 ± 0.0446 | 0.6423 | 0.5153 |
| 7 days | Decision Tree | 0.6163 ± 0.0438 | 0.6871 | 0.5557 |
| 30 days | Decision Tree | 0.5625 ± 0.0634 | 0.3383 | 0.5159 |

For the 1-day horizon, SVM and Decision Tree had almost equal mean CV F1:
0.606445 and 0.606343, respectively. The selection followed the predefined
ranking rule; this small difference does not establish statistical superiority.

## Selected Tuned Parameters

| Horizon | Parameters |
| --- | --- |
| 1 day — SVM | `C=0.1`, `gamma="scale"` |
| 7 days — Decision Tree | `max_depth=6`, `min_samples_leaf=5`, `class_weight=None` |
| 30 days — Decision Tree | `max_depth=3`, `min_samples_leaf=20`, `class_weight="balanced"` |

Other estimator settings are defined in `src/models.py`.
The best parameters for all 15 model/horizon combinations are recorded
in `cv_summary.csv`.

## Comparison with Always UP

| Horizon | Selected Accuracy | Always UP Accuracy | Selected F1 | Always UP F1 |
| --- | --- | --- | --- | --- |
| 1 day | 52.01% | 52.58% | 0.6423 | 0.6893 |
| 7 days | 56.39% | 54.95% | 0.6871 | 0.7092 |
| 30 days | 46.72% | 57.36% | 0.3383 | 0.7290 |

Using unrounded values, the accuracy differences are approximately
−0.58, +1.44, and −10.64 percentage points, respectively.

None of the CV-selected models exceeded Always UP in test F1.

## Interpretation

### 1-Day Horizon

The selected SVM detected 81.94% of actual UP outcomes, but its balanced
accuracy was 0.5037 and ROC-AUC was 0.5153.

Its accuracy and F1 were below Always UP. This run provides limited evidence
of useful direction discrimination at this horizon.

### 7-Day Horizon

The selected Decision Tree achieved the strongest result among the selected
models: 56.39% accuracy, 0.5301 balanced accuracy, and 0.5557 ROC-AUC.

Compared with Always UP, it correctly identified 484 NON-UP outcomes
but missed 402 UP outcomes. This produced 82 additional correct predictions,
or approximately 1.44 percentage points of accuracy improvement.

Its F1 remained below Always UP, so the improvement was not consistent
across evaluation metrics.

### 30-Day Horizon

The selected Decision Tree's F1 decreased from 0.5625 in CV to 0.3383
on the final test. UP recall was 23.75%, and accuracy was below Always UP.

Training majority predicted NON-UP, while 57.36% of test outcomes were UP.
This demonstrates a change in class proportions between training and test
for this horizon, although it does not by itself explain every model error.

## Baseline Interpretation

Always UP has recall 1 for UP and never identifies NON-UP.
Its balanced accuracy and ROC-AUC are both 0.5.

Its relatively high positive-class F1 reflects the frequency of UP outcomes
and should not be interpreted as strong market discrimination.

Training majority matched Always UP for the 1-day and 7-day horizons.
For 30 days, it predicted NON-UP and achieved 42.64% accuracy.

## Conclusion

The experiment completed the required evaluation protocol, but the selected
models did not show consistent improvement over the simple Always UP baseline.

The 7-day Decision Tree showed a modest accuracy improvement.
The 1-day and 30-day selections did not demonstrate a comparable advantage.

Multi-day labels overlap. These results alone do not establish statistical
significance or trading profitability. The reported model selections remain
the choices made from CV, rather than replacements chosen after seeing test results.