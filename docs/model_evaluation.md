# Model evaluation on validation

This page looks at how the two saved models and the market price behave on the validation
markets. **These are validation results, not final test results.** Nothing was trained,
tuned or selected to produce them.

| | Run |
|---|---|
| Dataset | `20261225T212308_097985Z` (validation only) |
| Logistic regression | `20261225T215024_780040Z` |
| XGBoost | `20261226T171911_146397Z` |
| This evaluation | `20261227T154525_974875Z` |

To repeat it, from the project root:

```powershell
.\.venv\Scripts\python.exe -m scripts.evaluate_validation
```

Each run saves `validation_diagnostics.json` and `manifest.json` in a new folder under
`artifacts/evaluation/`, which is not in Git. It needs the saved dataset and model runs,
which are not in Git either.

## Summary

- **The market price has the best score, or shares it, on every metric.** Neither model
  adds anything to it here.
- **Neither model is clearly better than the other.** XGBoost has better Brier score, log
  loss and ROC-AUC. Logistic regression has better accuracy, recall and F1, because
  XGBoost never answers YES.
- **XGBoost ranks markets well, but its probabilities are squeezed together.** They run
  only from 0.05 to 0.46.
- **The sample is too small to settle any of this:** 113 markets, 12 events, 11 YES.

## Answers at a threshold of 0.5

A probability of 0.5 or more counts as the answer YES. The threshold was fixed in advance.

| | XGBoost | Logistic regression | Market price |
|---|---|---|---|
| NO, answered NO (true negative, TN) | 102 | 99 | 102 |
| NO, answered YES (false positive, FP) | 0 | 3 | 0 |
| YES, answered NO (false negative, FN) | 11 | 4 | 4 |
| YES, answered YES (true positive, TP) | 0 | 7 | 7 |
| Accuracy | 0.903 | 0.938 | **0.965** |
| Precision | undefined | 0.700 | **1.000** |
| Recall | 0.000 | **0.636** | **0.636** |
| F1 | 0.000 | 0.667 | **0.778** |

- **Accuracy:** the share of all answers that are right.
- **Precision:** of the markets answered YES, the share that were YES, `TP / (TP + FP)`.
- **Recall:** of the markets that were YES, the share that were found, `TP / (TP + FN)`.
- **F1:** one number that is high only if precision and recall both are,
  `2TP / (2TP + FP + FN)`.

XGBoost never answers YES, so there is nothing to calculate its precision from. It is
reported as undefined (`null` in the JSON) and not as 0, which would suggest wrong YES
answers. Its accuracy of 0.903 looks good, but is exactly that of always answering NO.

Logistic regression finds as many YES markets as the market price does, but adds three
false alarms.

## Quality of the probabilities

| | XGBoost | Logistic regression | Market price |
|---|---|---|---|
| Brier score (lower is better) | 0.044 | 0.055 | **0.026** |
| Log loss (lower is better) | 0.164 | 0.190 | **0.090** |
| ROC-AUC (higher is better) | 0.964 | 0.918 | **0.988** |
| Lowest probability | 0.051 | 0.007 | 0.001 |
| Highest probability | 0.464 | 0.999 | 0.960 |
| Average | 0.096 | 0.155 | 0.101 |
| Median | 0.051 | 0.030 | 0.002 |
| Markets at 0.5 or more | 0 | 10 | 7 |

- **Brier score:** the average of `(probability - result)^2`.
- **Log loss:** punishes confident mistakes most.
- **ROC-AUC:** the chance that a random YES market gets a higher probability than a random
  NO market. It looks only at the order.

**Why a higher ROC-AUC does not make XGBoost better overall.** Dividing every probability
by two would leave ROC-AUC unchanged, although every probability would now be different.
So it can be high for a model whose probabilities are poor and which never answers YES,
as here. Which model is preferable depends on the use: a ranked list, a yes/no answer or a
probability. With 11 YES markets, the difference itself is also uncertain.

YES really happened in 9.7% of these markets. XGBoost's average of 9.6% is close to that,
but an average can be right while the single probabilities are not.

## Calibration

A model is calibrated if, among markets given about 30%, about 30% end in YES. Each bin
includes its lower limit, and the last one also includes 1. An empty bin has no averages.

| Bin | XGBoost: markets, predicted, actual | Logistic regression | Market price |
|---|---|---|---|
| 0.0 to 0.2 | 100, 0.052, 0.010 | 81, 0.030, 0.012 | 97, 0.021, 0.000 |
| 0.2 to 0.4 | 1, 0.329, 1.000 | 21, 0.274, 0.143 | 5, 0.263, 0.600 |
| 0.4 to 0.6 | 12, 0.444, 0.750 | 2, 0.481, 0.000 | 4, 0.455, 0.250 |
| 0.6 to 0.8 | empty | 2, 0.738, 0.500 | 1, 0.750, 1.000 |
| 0.8 to 1.0 | empty | 7, 0.981, 0.857 | 6, 0.916, 1.000 |

- **XGBoost is too cautious in both directions.** It never goes below 5%, although only 1
  of its 100 lowest markets ended in YES. Its 12 markets around 44% ended in YES 9 times.
- A likely reason is that 50 small steps (`learning_rate=0.05`), held back further by
  `reg_lambda=5`, do not move far from the starting point of 13.5%. This was not tested.
- **Logistic regression is confident, and sometimes wrong.** Market `541466` got 0.926 and
  ended in NO; its price was 0.480.
- Apart from the lowest bin, most bins hold a handful of markets. One market can move their
  actual frequency by anything from 5 to 100 percentage points. They are hints, not
  measurements.

These rows show that a lower threshold would let XGBoost find YES markets. Choosing one
from this table would be tuning on validation, so none was chosen.

## XGBoost feature importance

| Feature | Average gain | Splits |
|---|---|---|
| `last_price` | 6.88 | 25 |
| `rolling_mean_7` | 6.17 | 5 |
| `rolling_mean_3` | 4.99 | 16 |
| `rolling_std_7` | 2.22 | 3 |
| `rolling_std_3` | 2.05 | 1 |
| `price_change_24h` | not used | 0 |
| `price_points` | not used | 0 |
| `rolling_mean_7_missing` | not used | 0 |
| `rolling_std_7_missing` | not used | 0 |

**Gain** is the average improvement in the training objective when a tree splits on a
feature. **Splits** counts how often that happens. Read them together: an average over one
split says little. The names are read from the model itself, not assumed from their order.

46 of the 50 splits use the last price or a recent average price. The model mostly repeats
what the market already says, which fits with it not beating the market.

**Importance is not causation.** It describes how this model was built, and nothing more:

- It does not say that changing a feature would change the result of a market. A price
  does not cause an outcome; both reflect what is known about the event.
- The last price and the two averages are almost the same (correlation 0.98 or more). Which
  of them a tree uses is partly chance, so their order means little.
- An unused feature is not proven useless. It did not help these trees, on 96 markets.
- Gain comes from the training rows. It does not measure usefulness on new markets.

## Limitations

- **Small sample.** There are 113 markets, but only 11 YES. One YES market more or less
  moves recall by 9 percentage points.
- **Even fewer independent cases.** The markets come from 12 events, and no event has more
  than one YES. Markets of one event depend on each other, so the evidence is closer to 12
  cases than to 113. No confidence intervals are given.
- **Class imbalance.** With 90% NO, always answering NO scores 0.903 accuracy. Accuracy
  must be compared with that number, not with 0.5.
- **XGBoost was selected on these same rows.** It was the best of four candidates here, so
  its validation results may be optimistically biased. The size of any bias is unknown.
  Logistic regression had a single, fixed setting, so the comparison between the two models
  may be affected as well.
- **Repeated use.** Each decision made after looking at validation makes it less
  trustworthy as evidence. A change inspired by this page needs new data to be judged.
- **Not a live backtest.** Only 1 of 96 training markets had closed when the validation
  period begins, so a live model could not have learned from the others yet.
- **One short period.** Validation covers two prediction days in May 2025. Other periods
  may look different.

The XGBoost final test has not been run, and nothing here is a reason to run it.

## CPU vs GPU benchmark (Day 11)

This experiment compares the same PyTorch model-selection pipeline on a CPU and an NVIDIA Tesla T4 GPU using Kaggle. It uses the existing training and validation partitions. **The test partition was not included or used.**

| | CPU | GPU |
|---|---|---|
| Run | `20261227T185809_109289Z` | `20261227T185814_754772Z` |
| Device | CPU | CUDA (`cuda:0`) |
| Hardware | Kaggle CPU | NVIDIA Tesla T4 |
| Total runtime | 5.64 seconds | 6.74 seconds |
| Selected architecture | `[64, 32]` | `[64, 32]` |
| Best epoch | 127 | 127 |
| Training epochs | 177 | 177 |

### Validation results

| Metric | CPU | GPU |
|---|---:|---:|
| Accuracy | 0.92920354 | 0.92920354 |
| Brier score | 0.0413245443 | 0.0413245444 |
| Log loss | 0.1228134953 | 0.1228134946 |
| ROC-AUC | 0.98039216 | 0.98039216 |

The results are effectively identical. Minor differences in floating-point calculations are expected between devices.

### Findings

- **The CPU was faster for this workload.** It completed the experiment in 5.64 seconds, compared with 6.74 seconds on the GPU. The GPU took approximately 19.4% longer.
- **The selected model was identical.** Both devices selected the `[64, 32]` architecture and restored the checkpoint from epoch 127.
- **CUDA execution worked correctly.** Both candidate architectures trained and produced valid probabilities on the GPU during the preliminary dry run.
- **GPU acceleration did not help at this workload size.** With only 96 training rows and nine input features, GPU setup and execution overhead outweighed any computational savings in this experiment.

### Reproducibility and integrity

Both experiment manifests recorded:

- Git commit: `b2753a94a7ba4d7146824662d767c729262aeee5`
- Identical source-code SHA-256 fingerprints.
- Identical training, validation and reference-model input fingerprints.
- PyTorch version: `2.11.0+cu130`.
- Python version: `3.13.16`.
- Scikit-learn version: `1.10.0`.
- Random seed: `42`.
- `test_set_used: false`.
- Successful completion with no recorded errors.

All five output files in each run passed SHA-256 integrity verification after transfer from Kaggle.

### Interpretation and limitations

This benchmark demonstrates that the project supports both CPU and CUDA training with consistent model-selection results. It does **not** demonstrate a GPU speed advantage.

The timings cover the complete model-selection experiment, including setup and evaluation overhead. They are not isolated measurements of training throughput or GPU kernel performance.

The experiment also uses the same small dataset and validation partition as the original PyTorch experiment. It is an execution benchmark, not an independent evaluation of predictive performance.

The market-price baseline still outperforms PyTorch on all four validation metrics. GPU execution does not change that conclusion.