# Backward elimination — Round 1

## Question

Does removing one input from `compact_plus_return133` improve pooled balanced accuracy (BA)? Each comparison starts from the same seven features. No removals are cumulative.

The starting order was `rsi_31`, `distance_sma_36`, `volatility_133`, `volume_relative_31`, `candle_body_1`, `simple_return_93`, `simple_return_133`. All six retained columns keep their relative order in each run.

## Results

Positive changes favor removal. Changes are percentage points relative to the seven-feature reference, calculated before rounding. Wins count the model–horizon pairs with higher BA out of 15. Each pair pools predictions across its test months, then receives equal weight in the overall mean.

| Removed feature | BA | Change (pp) | Accuracy | UP F1 | ROC AUC | Wins |
|---|---:|---:|---:|---:|---:|---:|
| None (reference) | 52.431% | — | 52.39% | 0.5286 | 0.5338 | — |
| `volume_relative_31` | 52.553% | +0.122 | 52.53% | 0.5310 | 0.5330 | 10/15 |
| `rsi_31` | 52.445% | +0.014 | 52.46% | 0.5324 | 0.5316 | 7/15 |
| `candle_body_1` | 52.433% | +0.003 | 52.41% | 0.5295 | 0.5331 | 7/15 |
| `simple_return_133` | 52.216% | -0.215 | 52.26% | 0.5307 | 0.5347 | 5/15 |
| `simple_return_93` | 52.130% | -0.300 | 52.08% | 0.5257 | 0.5299 | 7/15 |
| `distance_sma_36` | 51.971% | -0.460 | 51.92% | 0.5252 | 0.5284 | 4/15 |
| `volatility_133` | 51.240% | -1.191 | 51.30% | 0.5272 | 0.5179 | 3/15 |

**The leading removal candidate is `volume_relative_31`.** Without it, BA rose by 0.122 percentage points to 52.553%. The improvement appeared in 10 of 15 model–horizon pairs and three of five years. The change at 30 days (+0.546 pp) outweighed a decline at seven days (−0.258 pp). ROC AUC slipped from 0.5338 to 0.5330.

Removing `volatility_133` produced the largest loss (−1.191 pp). Removing `rsi_31` or `candle_body_1` moved BA by less than 0.015 pp. The original Compact retained the highest mean ROC AUC (0.5347).

The leading six inputs are `rsi_31`, `distance_sma_36`, `volatility_133`, `candle_body_1`, `simple_return_93` and `simple_return_133`. This is a candidate for team review. The seven-feature reference and all original features are preserved.

## Stability

The three horizons average five models each. The yearly means average 15 pairs per decision year.

| Removed feature | 1 day | 7 days | 30 days | 2016 | 2017 | 2018 | 2019 | 2020 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None (reference) | 51.65% | 52.62% | 53.02% | 51.95% | 61.73% | 47.57% | 51.71% | 47.04% |
| `volume_relative_31` | 51.73% | 52.36% | 53.57% | 51.60% | 61.94% | 47.53% | 52.24% | 47.32% |
| `rsi_31` | 51.24% | 52.66% | 53.44% | 51.35% | 61.85% | 47.82% | 52.09% | 47.00% |
| `candle_body_1` | 51.34% | 52.53% | 53.44% | 51.20% | 61.78% | 47.75% | 52.12% | 47.17% |
| `simple_return_133` | 51.38% | 52.36% | 52.90% | 51.90% | 60.59% | 48.03% | 51.31% | 46.61% |
| `simple_return_93` | 51.67% | 52.90% | 51.82% | 51.55% | 60.73% | 47.42% | 51.61% | 47.03% |
| `distance_sma_36` | 51.21% | 51.75% | 52.96% | 51.78% | 60.68% | 47.60% | 51.83% | 45.96% |
| `volatility_133` | 51.11% | 51.40% | 51.21% | 49.11% | 56.35% | 45.69% | 51.27% | 51.29% |

The strongest year was 2017. Excluding its test predictions reduces the leading candidate to 50.168% BA and the reference to 50.068%. The sensitivity column `ba_without_2017` in [removal_summary.csv](removal_summary.csv) pools confusion counts from the other four years before averaging over model–horizon pairs. It does not alter training or the primary ranking. [Model and horizon results](model_horizon_comparison.csv) include all 120 comparisons and the number of years above 50% BA. CSV metrics are fractions except columns marked in percentage points.

These 2016–2020 data also informed earlier feature selection. Small changes can reflect selection noise. The results do not establish statistical significance or performance in later years.

## Reproducibility

- Reference results from [Adam's forward round](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/tree/c1f4250f60d4d24419f7b97ba4f9df35abc98055/results/summary/feature_experiments/feature_sets/compact_plus_return133) and the [existing Compact run](../compact/) at `7be6375` were reused. Removing `simple_return_133` exactly reproduces the Compact input list.
- The six new experiments ran two at a time in 10 minutes 17 seconds of wall time. They used the unmodified shared runner from `f23c364`, Python 3.12.10, seed 42 and no tuning. The rolling 12-month training windows purge overlapping labels before each one-month test. Preprocessing is fitted on training rows only.
- Each new run produced 900 fits, 119,145 predictions, 15 pooled scores and 75 yearly scores. New totals were 5,400 fits, 714,870 predictions, 90 pooled scores and 450 yearly scores. Each run matched E00 rolling observations and labels. Single-class months have undefined monthly BA and ROC AUC. All their predictions contribute to pooled and annual scores.
- Raw prediction files are kept locally. The shared runner refuses to overwrite existing result directories.

### Commands for a fresh reproduction

Run from the repository root in the project environment. The loop skips existing manifests and stops if it finds an output directory without a manifest. For a full reproduction, use a separate checkout with the new configuration and no generated output folders.

```powershell
python -m pytest tests/test_feature_experiments.py tests/test_feature_sets.py tests/test_backward_round1.py -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
$root = "results/summary/feature_experiments/feature_sets"
$removed = "rsi_31", "distance_sma_36", "volatility_133", "volume_relative_31", "candle_body_1", "simple_return_93"
foreach ($feature in $removed) {
    $name = "backward_without_$feature"
    if (Test-Path "$root/$name/manifest.json") { continue }
    if (Test-Path "$root/$name") { throw "Inspect existing output for $name" }
    python -m src.feature_experiments.feature_set_runner --feature-set $name
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $name" }
}
```
