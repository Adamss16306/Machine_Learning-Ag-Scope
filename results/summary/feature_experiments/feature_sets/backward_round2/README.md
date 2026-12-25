# Backward elimination — Round 2

**Stop at six features.** Each of the six independent removals reduced overall balanced accuracy (BA). The [Round 1 winner](../backward_without_volume_relative_31/) scored **52.553%**. The closest five-feature set scored 52.456% after dropping `candle_body_1`, a loss of 0.097 percentage points (pp). Under the agreed stopping rule, backward elimination ends here.

Keep `rsi_31`, `distance_sma_36`, `volatility_133`, `candle_body_1`, `simple_return_93` and `simple_return_133`, in that order. This set differs from the [seven-feature forward winner](https://github.com/Adamss16306/Machine_Learning-Ag-Scope/blob/c1b6ddb8675922b4e4ec7feba1a6fc97171ce13c/docs/feature_sets/README_Forward_Selection.md) only by the removal of `volume_relative_31`. Its screening advantage over that set (52.431%) is 0.122 pp.

## Overall comparison

Each model and horizon pair pools predictions across the 60 test months. The 15 pairs carry equal weight. Changes use unrounded BA relative to the six-feature set. Wins count pairs with strictly higher BA. F1 treats UP as positive.

| Removed feature | BA | Δ BA (pp) | Accuracy | ROC AUC | F1 | Pair wins |
|---|---:|---:|---:|---:|---:|---:|
| **Keep all six** | 52.553% | — | 52.529% | 0.5330 | 0.5310 | — |
| `candle_body_1` | 52.456% | -0.097 | 52.428% | 0.5322 | 0.5297 | 7/15 |
| `simple_return_133` | 52.371% | -0.182 | 52.409% | 0.5347 | 0.5326 | 6/15 |
| `rsi_31` | 52.115% | -0.438 | 52.099% | 0.5293 | 0.5264 | 3/15 |
| `simple_return_93` | 52.020% | -0.533 | 51.965% | 0.5291 | 0.5237 | 8/15 |
| `distance_sma_36` | 51.912% | -0.641 | 51.873% | 0.5280 | 0.5253 | 2/15 |
| `volatility_133` | 50.953% | -1.600 | 51.004% | 0.5165 | 0.5243 | 0/15 |

Removing `volatility_133` hurt every pair. Removing `simple_return_133` produced the highest ROC AUC and F1, but reduced the primary metric by 0.182 pp. [Full comparison](removal_summary.csv)

## Yearly stability and the effect of 2017

| Removed feature | 2016 | 2017 | 2018 | 2019 | 2020 | SD (pp) | BA excl. 2017 | Δ excl. (pp) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Keep all six** | 51.604% | 61.944% | 47.529% | 52.243% | 47.323% | 5.31 | 50.168% | — |
| `candle_body_1` | 51.067% | 62.200% | 47.712% | 51.895% | 47.382% | 5.38 | 49.984% | -0.184 |
| `simple_return_133` | 52.094% | 60.791% | 48.129% | 51.655% | 46.611% | 4.93 | 50.211% | +0.043 |
| `rsi_31` | 50.809% | 62.202% | 47.391% | 51.683% | 46.457% | 5.61 | 49.564% | -0.604 |
| `simple_return_93` | 51.228% | 60.809% | 47.126% | 51.741% | 46.980% | 5.03 | 49.789% | -0.379 |
| `distance_sma_36` | 51.709% | 61.155% | 47.511% | 51.125% | 46.152% | 5.25 | 49.599% | -0.569 |
| `volatility_133` | 48.252% | 56.511% | 45.575% | 50.844% | 51.124% | 3.63 | 49.481% | -0.687 |

The six-feature set exceeded the 50% Always UP baseline in three of five years. Its 2017 BA reached 61.944%, while both 2018 and 2020 fell below 48%. Excluding 2017 reduced pooled BA to **50.168%**. Only the removal of `simple_return_133` beat this reduced-sample reference, by 0.043 pp. This sensitivity check leaves the original selection rule unchanged.

Yearly values average the 15 pairs within each decision year. SD is the population standard deviation of the five yearly means. For the sensitivity check, we excluded decisions made in 2017, pooled the remaining predictions within each pair and recomputed all four metrics, including ROC AUC. Training windows stayed unchanged. [Annual metrics](by_year.csv) and [pair scores excluding 2017](excluding_2017_by_pair.csv)

## Model and horizon results

The first five columns average BA across three horizons per model. The last three average BA across five models per horizon.

| Removed feature | Decision tree | Naive Bayes | Random forest | SVM | XGBoost | 1 day | 7 days | 30 days |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Keep all six** | 52.647% | 52.055% | 53.082% | 51.884% | 53.095% | 51.728% | 52.365% | 53.565% |
| `candle_body_1` | 52.519% | 51.864% | 53.234% | 51.716% | 52.947% | 51.061% | 52.713% | 53.595% |
| `simple_return_133` | 53.708% | 51.321% | 53.068% | 51.002% | 52.757% | 51.387% | 52.305% | 53.422% |
| `rsi_31` | 51.137% | 51.640% | 52.954% | 51.858% | 52.986% | 51.035% | 52.345% | 52.966% |
| `simple_return_93` | 51.795% | 51.815% | 52.354% | 51.497% | 52.639% | 51.636% | 52.938% | 51.485% |
| `distance_sma_36` | 51.814% | 50.874% | 52.846% | 51.601% | 52.426% | 51.145% | 51.645% | 52.946% |
| `volatility_133` | 51.183% | 51.328% | 50.577% | 50.838% | 50.838% | 50.721% | 51.044% | 51.094% |

For the six-feature set, XGBoost at seven days was the highest scoring pair (54.291%). The 30-day horizon had the highest mean BA (53.565%). Dropping `simple_return_93` improved seven-day BA by 0.574 pp but cost 2.080 pp at 30 days. This explains why that removal lost overall despite winning eight pairs.

See [models](by_model.csv), [horizons](by_horizon.csv) and [all 105 model and horizon results](model_horizon_comparison.csv) for metrics and matched BA changes. CSV rates are fractions unless marked in percentage points.

## Scope and verification

- The [Round 1 reference](../backward_round1/) at `6cb2123` was reused. Each new run omitted a different input from the same starting set and preserved the order of the other five.
- The shared feature set runner at `f23c364` used XAGUSD H4, Python 3.12.10, seed 42 and no tuning. It fitted preprocessing on training data only. Each rolling 12-month training window excluded training labels reaching or crossing the next one-month test boundary.
- Each run produced 900 fits, 119,145 predictions, 15 pooled scores and 75 yearly scores. The six new runs totalled **5,400 fits and 714,870 predictions**, with 90 pooled and 450 yearly scores. Every model matched the E00 rolling baseline on decision times, targets and labels. Confusion counts and ROC AUC were checked against local predictions. Monthly BA and ROC AUC are undefined for single-class months.
- Screening used 2016–2020 decisions with targets before January 2021. Validation and final test data stayed outside feature selection. Repeated comparisons on the same screening period can favor small, unstable gains. The results establish neither statistical significance nor performance on unseen years.

## Reproduce the comparison

Run from the repository root with the project dependencies installed. The default command uses the committed summaries and the table of scores excluding 2017. It verifies the retained confusion counts against the yearly files and requires no model fitting.

```powershell
python -m pytest tests -q
if ($LASTEXITCODE -ne 0) { throw "Tests failed" }
python -m src.feature_experiments.backward_round2
```

To rebuild the sensitivity table from all seven local `predictions.csv` files, run `python -m src.feature_experiments.backward_round2 --from-predictions`. Raw predictions stay local. For a fresh training run, use a separate checkout with the baseline available and the seven output directories absent. The runner refuses to overwrite existing directories.

```powershell
$sets = @("backward_without_volume_relative_31")
$features = "rsi_31", "distance_sma_36", "volatility_133", "candle_body_1", "simple_return_93", "simple_return_133"
foreach ($feature in $features) { $sets += "backward_r2_without_$feature" }
foreach ($name in $sets) {
    python -m src.feature_experiments.feature_set_runner --feature-set $name
    if ($LASTEXITCODE -ne 0) { throw "Training failed for $name" }
}
python -m src.feature_experiments.backward_round2 --from-predictions
```
