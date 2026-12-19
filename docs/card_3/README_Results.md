# Feature Importance: Methods and Results

Part of **Card 3: Feature importance**.

## SVM: 1-Day Horizon

The selected SVM settings are refitted separately within each of the
five purged expanding training CV folds.

Importance is measured on each fold's validation rows:

```text
importance = original validation F1 - permuted validation F1
```

For each feature, contiguous blocks of five observed rows are reordered.
Order inside each block is preserved. Five permutations are evaluated
per fold, giving 25 importance measurements per feature.

The random seed is 42. Reported standard deviations describe variation
across folds and repeats; they are not confidence intervals.

The average unpermuted validation F1 is checked against the saved
Part A CV F1.

### Highest Mean Importances

| Feature | Mean Validation F1 Drop |
| --- | --- |
| `atr_14` | 0.003159 |
| `day_of_week` | 0.002586 |
| `return_0` | 0.002266 |
| `bollinger_position` | 0.000824 |
| `return_lag_6` | 0.000415 |

These changes are small. Their stability should be assessed using
the exported standard deviations and individual permutation results.

Negative importance values are preserved.

## Decision Trees: 7-Day and 30-Day Horizons

Built-in importance measures the normalized contribution of each feature
to impurity reduction in the fitted training tree.

One-hot column importances are summed under their original categorical
feature. Encoded-column details are also exported.

### 7-Day Horizon: Highest Importances

| Feature | Importance |
| --- | --- |
| `volatility_36` | 0.473752 |
| `macd` | 0.132416 |
| `macd_signal` | 0.121628 |
| `atr_14` | 0.073032 |
| `rsi_14` | 0.068115 |

### 30-Day Horizon: Nonzero Importances

| Feature | Importance |
| --- | --- |
| `macd_signal` | 0.448489 |
| `atr_14` | 0.292009 |
| `volatility_36` | 0.259502 |

Only these three original features have nonzero importance in the
selected 30-day tree. Zero importance means the fitted tree did not
use the feature for splitting; it does not establish that the feature
is generally useless.

## Interpretation Limits

- Importance describes model reliance, not causal effects.
- Correlated predictors can share or mask importance.
- Tree impurity importance can favor features with more split options.
- Tree importance and SVM F1 drops use different units and should not
  be compared directly.
- SVM analysis reuses the training CV folds used for model selection.
  It is an exploratory explanation, not an independent performance estimate.
- These results do not establish predictive improvement over baselines.