# PredictX project notes

A working log of decisions, open questions and progress.

## Open questions

- [ ] Does the license of the Polymarket data allow this use?
- [ ] Should the prediction horizon stay at seven days before the scheduled market end? That is the current implementation.
- [ ] Stay on Python 3.15 or rebuild `.venv` with 3.11?
- [ ] Move the project out of OneDrive? Syncing `.venv` is slow and can lock files.
- [ ] How can historical label-availability timestamps be obtained reliably for realistic backtesting?

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-24 | Use the existing Python 3.15 `.venv` for now | Python 3.11 is not installed, and all dependencies install on 3.15 |
| 2026-12-24 | Train on Kaggle when a GPU is needed | GPU experiments run remotely |
| 2026-12-24 | Use SQLite for storage | Built into Python; no database server to run |
| 2026-12-24 | Collect markets from Gamma `/markets/keyset`, not `/markets` | `/markets` is deprecated and rejects large offsets |
| 2026-12-24 | Save raw API pages unchanged, one folder per run | Fields we do not extract yet are never lost |
| 2026-12-24 | Record a winner only if a market is closed, its `umaResolutionStatus` is `resolved`, and exactly one price is 1 with the rest 0 | Closed does not mean resolved. 54 of 54 markets checked against the CLOB API's `winner` flag agreed |
| 2026-12-24 | Get prices from Data API `/v2/prices-history` | The CLOB route returns 410 Gone |
| 2026-12-24 | Treat every price as up to 12 hours wide at the cutoff | We request 3-hour spacing and the API labels it so, but the June 2025 data is 12 hours apart |
| 2026-12-24 | Drop the final payout, but keep other prices of 0 or 1 | The API adds the payout to the end of the series, even to ranges ending before the close |
| 2026-12-24 | Allow only listed features (`app/features/build_features.py`) | `markets.parquet` describes markets after they ended |
| 2026-12-24 | Use only complete, error-free collection runs | A failed run can hold the wrong markets; a partial one is a one-sided sample |
| 2026-12-24 | Group markets by `event_id` | Markets of one event share a result, so they must stay in one split |
| 2026-12-24 | Every stage writes a new run folder, with its manifest last | An earlier result is never overwritten, and an interrupted run is never used |
| 2026-12-24 | Stop on an invalid feature row instead of dropping it | Dropping rows hides faults and quietly changes which markets are used |
| 2026-12-24 | Prediction time = `end_date` minus 7 days (provisional) | The closing time is not known in advance; the end date is scheduled |
| 2026-12-25 | Measure the 24-hour change by `available_at`, with a 12-hour limit on price age | By `observed_at`, the two prices would be only 12 hours apart. An older price would not describe 24 hours |
| 2026-12-25 | Remove `hours_since_last_price` | It was 12 for all 236 markets |
| 2026-12-25 | Split by prediction time, keeping each event whole; never shuffle | Markets of one event share a result, and random rows would mix later markets into training |
| 2026-12-25 | Initially fill missing values with training medians for `rolling_mean_7` and `rolling_std_7` only (superseded on 2026-12-27) | No other feature had gaps in the original 236-market dataset |
| 2026-12-25 | Compare every model with the market price itself | A model that cannot beat the price adds nothing to it |
| 2026-12-25 | Score the test set only with `--final-test` | Each decision made after seeing test results makes them less trustworthy |
| 2026-12-26 | XGBoost: use `min_child_weight=1`, not 5 | With 5, the 96 training rows hardly allow one split. Decided from training counts, before any training |
| 2026-12-26 | XGBoost: one final test per set of test markets, recorded in `final_tests/` | A rule that can be avoided with a new run ID or folder does not protect the test set |
| 2026-12-27 | PyTorch: compare a large and a small network | 2,753 parameters are many for 96 training rows, so a network with 89 is trained next to it |
| 2026-12-27 | PyTorch: scale the features, but do not limit them to the training range | Chosen before training. Values far outside that range, as in `price_points`, therefore reach the network |
| 2026-12-27 | Expand the historical dataset to May 24–June 8, 2025 | The earlier complete collection covered only June 1–8; the additional week increased coverage to 498 usable markets across 69 events |
| 2026-12-27 | Impute all five potentially missing price-history features using training-only medians and add missing indicators | Missing history affects `price_change_24h`, rolling means and rolling standard deviations; indicators preserve information about unavailable history |
| 2026-12-27 | Treat the new chronological split as preliminary, not a live backtest | Reliable historical label-availability timestamps are unavailable; `closedTime` and related fields do not establish when labels first became available |
| 2026-12-31 | Store how the saved models used each market (`model_role`) apart from `partition` | `partition` belongs to the newer dataset, and labels 262 markets `train` that no saved model learned from |
| 2026-12-31 | Read diagnostics only from fixed, fingerprinted files | One of the folders also holds test results, and a changed file must not be shown as a result |
| 2026-12-31 | Purpose: a quantitative prediction research application that evaluates saved models against market-implied probabilities, and exposes historical predictions, prices and diagnostics through an API and a planned dashboard | Records what the implementation already established |
| 2026-12-31 | Target: the probability that a Polymarket market resolves YES, as binary classification | Labels are verified YES or NO results, and all three saved models estimate this probability |
| 2026-12-31 | Data source: historical Polymarket market metadata (Gamma API) and price history (Data API) | The whole data pipeline is built on it. Its license still has to be checked |
| 2026-12-31 | Evaluate with accuracy, Brier score, log loss and ROC-AUC, against the market-implied probability | Accuracy alone is weak evidence, because most markets resolve NO. The market price is the baseline to beat |
| 2026-12-31 | Keep the horizon of seven days before the scheduled market end for now | All current features and saved models use it. It remains an open question |

## Progress

The Day 9–10 model results below were produced on the earlier 236-market dataset. The expanded Day 12 dataset has not been used for model training or evaluation.

### 2026-12-24: Phase 1, setup

- Inspected the project folder and Python environment.
- Installed `requirements.txt` into `.venv`, which previously held only pip.
- Wrote `CLAUDE.md`, `README.md` and these notes.
- Added `tests/test_environment.py` to check the environment.
- Added the `.gitkeep` files that `.gitignore` refers to.

### 2026-12-24: Market data collection

- Extended `app/data/collect_markets.py` with pagination, retries, validation,
  raw page storage and field extraction, and added tests.
- `category` was absent from all 300 open markets sampled, so tags are collected too.
- Closed markets can have outcome prices of 0 and 0, so prices alone do not
  always show which outcome won.

### 2026-12-24: Preprocessing

- Added `app/data/preprocess.py`: raw JSON to `data/processed/markets.parquet`,
  plus `data_quality_report.json`, with tests.
- The 500 markets collected so far contain no verified outcomes. The 200 closed
  ones date from 2020-2021 and have no resolution status, so they get no label.
- Recent closed markets do have verifiable outcomes, but the collector starts
  from the oldest and cannot yet filter by date.

### 2026-12-24: Historical prices

- Added an end-date range to `app/data/collect_markets.py`.
- Added `app/data/collect_price_history.py`, with tests. It confirms each label
  against the on-chain payout and removes prices not known at prediction time.
- Markets ending 1-8 June 2025: 236 of 272 eligible markets have usable prices.
  They come from only 33 events, and 30 of them resolved YES.

### 2026-12-24: Fixes after review

**Features and labels are separate.** Raw data stays in `data/raw/`. Results go to
`labels.parquet`. Model inputs go to `features.parquet`, which may only hold the
columns listed in `FEATURE_COLUMNS`. Text, tags, categories and dates are not
allowed: all 236 usable markets were modified after prediction time, and the API
does not say what changed. No edit was proven, but none can be ruled out.

**Failed and partial runs are left out.** `app/data/preprocess.py` reads each
`manifest.json` and lists its decisions in `data_quality_report.json`. A run that
stopped at `--max-pages` counts as partial. The files stay in `data/raw/`.

**Events.** `event_id` is the same for all markets linked through any event.
`event_ids` and `series_ids` keep the original links. Recurring series are not
merged into one group.

**What price timestamps mean.** The API documents only that a price was seen
somewhere in its window. Our evidence suggests the moment of the timestamp itself:

- In 272 histories, no first price came before trading opened, and no last price
  came after the market closed.
- In 31 of 35 windows with a clear move, real trades were closer to the price at
  the start of the window than at the end.

This is not proof, so the 12-hour assumption stays.

**Rebuilds keep the original settings.** `--rebuild` uses the horizon, sample size
and seed in the original manifest, and stops if one is missing. The new manifest
lists anything that differs under `settings_changed`.

**Damaged runs are left out too.** Page numbers, market counts, page links, and the
closed and date filters must all agree with the run's manifest.

**One form for every ID.** Gamma sends event IDs as text and the Data API sends them
as numbers. `canonical_id()` makes them equal before markets are grouped.

**Labels carry their evidence.** `labels.parquet` names the winning token, the payout
that proves it and the raw file it came from. For a market that resolved NO, the
evidence is that the YES token paid 0.

**Cross-checks have a status:** `passed`, `failed`, `inconclusive` or `not_run`.
`complete: true` alone does not mean that any were made.

### 2026-12-24: Validation, provenance and run folders

**Final data pipeline.** Each step reads the latest finished run of the step before,
or the one you name.

| Step | Module | Writes, in `data/` |
|---|---|---|
| 1. Collect markets | `app.data.collect_markets` | `raw/markets/<run>/`, `processed/markets/<run>.json` |
| 2. Clean and label | `app.data.preprocess` | `processed/market_tables/<run>/` |
| 3. Collect or rebuild prices | `app.data.collect_price_history` | `raw/price_history/<run>/` (new downloads only), `processed/price_history/<run>/` |
| 4. Build features | `app.features.build_features` | `processed/features/<run>/` |

**Old files.** `data/processed/markets.parquet` and `data_quality_report.json` come
from before run folders. They are kept, but nothing reads or updates them now.
Feature folders without a `manifest.json` are named after their price run.

**Validation.** Prices must be present, unique and from 0 to 1. Every usable market
must have exactly one feature row with possible values. Input prices are checked
too, because pandas silently skips a missing last price and uses an older one.

**Provenance** (`app/provenance.py`). Each manifest records:

- the pipeline version, Git commit, and whether the pipeline code matched that commit;
- a fingerprint of the code itself, which holds even when it was not committed;
- the settings, random seed and package versions;
- fingerprints of the inputs and outputs.

If Git cannot give a commit, `commit` is null, `commit_status` is `unavailable` and
the reason is recorded. Raise `PIPELINE_VERSION` by hand when a change can alter the
data.

**What this does not promise.** A fingerprint shows that a file changed; it cannot
restore it. An old dataset can be rebuilt only while its inputs and code exist. Runs
without a `provenance` entry cannot be confirmed as rebuildable at all. `data/` is
not in Git, so it needs its own backup. To check a run:

```powershell
.\.venv\Scripts\python.exe -m app.provenance data/processed/features/<run_id>
```

### 2026-12-25: Feature engineering

P is prediction time. A price is eligible if `available_at <= P`. The eligible prices
of a market, from old to new, are x1 to xn.

| Feature | Formula | NaN when |
|---|---|---|
| `last_price` | xn, which must have become available less than 12 hours before P | never: a market without one stops the build |
| `price_change_24h` | `last_price`, minus price available at P - 24h | the earlier price is missing, or became available 12 hours or more before P - 24h |
| `rolling_mean_3`, `rolling_mean_7` | sum of the latest k prices / k | n < k |
| `rolling_std_3`, `rolling_std_7` | sqrt(sum((x - mean)^2) / (k - 1)) over the latest k prices | n < k |
| `price_points` | n | never |
| `price_history_days` | last minus first `observed_at`, in days | never |

- `price_history_days` used to run up to prediction time, so it is now 0.5 lower.
- NaN is never filled in here. Any filling must be learned from training data only.
- Each feature manifest counts the missing values and gives the reason. In this data,
  one market (3 prices) has no `rolling_mean_7` or `rolling_std_7`.
- There is no 1-hour change: the newest price before that moment is 11 hours older.

Limits found in this data:

- `price_history_days` is exactly `(price_points - 1) / 2` for all 236 markets, so the
  two carry the same information.
- `last_price`, `rolling_mean_3` and `rolling_mean_7` are almost the same (correlation
  0.99).
- The price did not change over 24 hours in 103 markets, nor over the latest 7 prices
  in 59. We cannot tell a steady price from a lack of trading.
- Rolling windows count prices, not hours. They cover equal times only while prices
  stay 12 hours apart.

### 2026-12-25: Dataset preparation

`app/models/prepare_dataset.py` joins one feature run with the labels of the price run
it was made from, and writes `data/processed/datasets/<run>/`. No model is trained.

| Partition | Prediction dates (UTC) | Markets | Events | YES | NO |
|---|---|---|---|---|---|
| Training | 25-26 May 2025 | 96 | 15 | 13 | 83 |
| Validation | 27-28 May 2025 | 113 | 12 | 11 | 102 |
| Test | 29-30 May 2025 | 27 | 6 | 6 | 21 |

**This is a preliminary research split, not a realistic live backtest.** Predictions
are made 7 days before a market is due to end, so results arrive after the next
partition has begun. Only 1 of 96 training markets had closed when validation begins,
and 4 of 113 validation markets when the test begins. A live model could not have
learned from the rest yet. Later, split by the time each label became available; that needs a
longer period of data. `summary.json` records these counts under `label_availability`.

**Times.** All prediction times are 12:00 UTC, which is 8:00 AM EDT in Ontario in May
(UTC-4). Code, files and partition dates use UTC. In winter, 12:00 UTC would be 7:00 AM
EST (UTC-5).

**Nine predictors:** `last_price`, `price_change_24h`, `rolling_mean_3`,
`rolling_mean_7`, `rolling_std_3`, `rolling_std_7`, `price_points`,
`rolling_mean_7_missing` and `rolling_std_7_missing`. `market_id`, `event_id` and
`prediction_time` are for reference only. `price_history_days` is left out because it
repeats `price_points`.

**Missing values.** The medians are learned from training rows only, and saved in the
manifest so that new markets can be treated the same way. Only market 546962, in
training, has gaps. The two indicators are therefore identical, and 1 for one row.

**Provenance.** `app/provenance.py` does not cover `app/models/`, so the module records
its own fingerprint as an input, and `code_matches_commit` also requires the module to
be committed.

### 2026-12-25: Baseline model

`app/models/baseline.py` trains logistic regression and compares it with the market's
own forecast, probability of YES = `last_price`.

**How logistic regression works**

1. Each feature is scaled with the training mean and standard deviation, so that all
   use comparable units: `z = (x - mean) / deviation`.
2. The scaled features are added up with weights: `score = b + w1*z1 + ... + w9*z9`.
   A positive weight pushes towards YES, and a negative one towards NO.
3. The sigmoid turns any score into a probability: `p = 1 / (1 + e^(-score))`. A score
   of 0 gives 0.5, 2 gives about 0.88, and -2 about 0.12.
4. Training looks for the weights with the lowest log loss, the average of
   `-log(probability given to what really happened)`. Confident mistakes cost most.
   A penalty on large weights (`alpha=1.0`) limits overfitting.

The score is the log-odds, `log(p / (1 - p))`: raising z by 1 multiplies the odds of YES
by `e^w`. Do not read the weights one by one here. `last_price` and the rolling means
are almost the same (correlation 0.98 or more), so the model divides weight among them
almost arbitrarily.

**Metrics.** Accuracy is the share of right answers at a threshold of 0.5. Brier score is
the average of `(p - result)^2`. Log loss is described above. ROC-AUC is the chance that a
random YES market is ranked above a random NO market. Lower is better for Brier score
and log loss, and higher for the other two.

**Results** of run `20261225T215024_780040Z`, trained on 96 markets (13 YES):

| | Validation: model | Validation: market | Final test: model | Final test: market |
|---|---|---|---|---|
| Accuracy | 0.938 | **0.965** | 0.815 | **0.926** |
| Brier score | 0.055 | **0.026** | 0.111 | **0.060** |
| Log loss | 0.190 | **0.090** | 0.890 | **0.199** |
| ROC-AUC | 0.918 | **0.988** | 0.929 | **0.968** |
| Accuracy of always NO | 0.903 | 0.903 | 0.778 | 0.778 |

Validation has 113 markets (11 YES), and the test 27 (6 YES). **The model did not beat the
market price on any metric.** The test ran once, after the code was final, and nothing
was changed because of it.

**A known weakness.** Training markets have at most 59 `price_points`, but later ones have
up to 473. A straight-line score keeps growing beyond what the model has seen: for test
market 508809, this feature alone moves the probability to almost 1, while the price is
0.144. Validation shows the same problem. A later version could limit or transform this
feature, chosen on validation. This test set can no longer judge that fairly, because
the problem was partly found by looking at it. New data is needed.

**Limits of this evidence**

- 13 YES markets are very few for nine weights, and the test has only 6 events. Neither
  can show which approach is better in general.
- YES markets are 13.5% of training, 9.7% of validation and 22.2% of the test. Accuracy is
  therefore weak evidence: always answering NO already scores 0.778 to 0.903.
- No class weights are used, because they would distort the probabilities.
- The split is preliminary: see "Dataset preparation". Most training results were not yet
  known at the validation prediction times.

**Files.** Each run is in `artifacts/baseline/<run>/`. A `.joblib` file can run code when
loaded, so load only your own, through `load_model()`, which checks the fingerprint and
the scikit-learn version first.

### 2026-12-26: XGBoost, selection on validation

`app/models/xgboost_model.py` trains four XGBoost models on the training rows, and
selects one on validation. **The final test has not been run.**

**How it works.** Every market starts at the training share of YES, 13.5%. Small decision
trees are then added one by one, and each corrects a part of the remaining error.
`max_depth` is how many questions in a row a tree may ask, and `learning_rate=0.05` keeps
each correction small. A split needs `min_child_weight` on each side, counted as the sum
of `p * (1 - p)` and not in rows. At 13.5%, a row counts for 0.117, so an 80% sample adds
up to about 9, while a limit of 5 needs 10 for a single split.

**Selection rule:** lowest validation Brier score, then log loss, then lower depth, then
fewer trees. The selected model is not trained again on training plus validation.

**Results** of run `20261226T171911_146397Z`, seed 42, on validation (113 markets, 11 YES):

| Depth | Trees | Training Brier | Validation Brier | Validation log loss |
|---|---|---|---|---|
| 1 | 25 | 0.0830 | 0.0577 | 0.2068 |
| **1** | **50** | 0.0674 | **0.0444** | 0.1635 |
| 2 | 25 | 0.0829 | 0.0581 | 0.2069 |
| 2 | 50 | 0.0662 | 0.0453 | 0.1626 |

| Validation | XGBoost | Logistic regression | Market price |
|---|---|---|---|
| Accuracy | 0.9027 | 0.9381 | 0.9646 |
| Brier score | 0.0444 | 0.0547 | 0.0264 |
| Log loss | 0.1635 | 0.1904 | 0.0899 |
| ROC-AUC | 0.9643 | 0.9180 | 0.9875 |

**What this shows**

- XGBoost is better than logistic regression on Brier score, log loss and ROC-AUC, but
  not on accuracy. **It does not beat the market price on any metric.**
- It never gives a probability of 0.5 or more, so it answers NO for every market. Its
  accuracy is exactly that of always answering NO.
- Depth 1 and depth 2 with 50 trees differ by 0.0009 in Brier score, and log loss prefers
  the other one. That is too close to call with 11 YES markets.
- 50 trees beat 25 at both depths, so the models may still be learning too little.
- The selected model's validation results may be optimistically biased, because it was
  chosen on these same rows. The size of any bias is unknown.
- It uses only the price averages, their deviations and the last price. `price_points`
  is not used, so the weakness of the baseline does not affect it.

**The final test works once.** `--final-test SELECTION_RUN_ID` loads the saved model. Before
scoring, it creates a record in `final_tests/`, named after a fingerprint of the test
market IDs. Any later attempt on the same markets is refused, whatever the model, run ID,
dataset folder or output folder, even if the first one crashed. Commit the record. Someone
who deletes it or edits the code can still get around it, but Git would show that. A test
set with even one market more or fewer counts as a different one. The guard covers
XGBoost only, not the `--final-test` option of `baseline.py`.

This test set was already used for the baseline on Day 7 and its results are described
above, so it is weaker evidence than new data would be.

### 2026-12-27: Day 9 — Validation diagnostics

`scripts/evaluate_validation.py` examines the saved models on the validation rows. **No
training or tuning took place on Day 9, and the XGBoost final test remains unused.** The
full explanation is in `docs/model_evaluation.md`.

| | Run |
|---|---|
| Dataset | `20261225T212308_097985Z` (validation only) |
| Logistic regression | `20261225T215024_780040Z` |
| XGBoost | `20261226T171911_146397Z` |
| Evaluation | `20261227T154525_974875Z` |

**Results** on validation (113 markets, 12 events, 11 YES), at the fixed threshold of 0.5:

| | XGBoost | Logistic regression | Market price |
|---|---|---|---|
| TN / FP / FN / TP | 102 / 0 / 11 / 0 | 99 / 3 / 4 / 7 | 102 / 0 / 4 / 7 |
| Accuracy | 0.903 | 0.938 | 0.965 |
| Precision | undefined | 0.700 | 1.000 |
| Recall | 0.000 | 0.636 | 0.636 |
| F1 | 0.000 | 0.667 | 0.778 |
| Brier score | 0.044 | 0.055 | 0.026 |
| Log loss | 0.164 | 0.190 | 0.090 |
| ROC-AUC | 0.964 | 0.918 | 0.988 |

- **Neither model beats the market price on any metric.** Logistic regression equals it on
  recall only.
- **Neither model is clearly better than the other.** XGBoost has the better Brier score,
  log loss and ROC-AUC, and logistic regression the better accuracy, recall and F1.
- XGBoost never answers YES. Its precision is therefore undefined, and its accuracy is
  that of always answering NO.

**Calibration**, as number of markets, average prediction and actual share of YES:

| Bin | XGBoost | Logistic regression | Market price |
|---|---|---|---|
| 0.0 to 0.2 | 100, 0.052, 0.010 | 81, 0.030, 0.012 | 97, 0.021, 0.000 |
| 0.2 to 0.4 | 1, 0.329, 1.000 | 21, 0.274, 0.143 | 5, 0.263, 0.600 |
| 0.4 to 0.6 | 12, 0.444, 0.750 | 2, 0.481, 0.000 | 4, 0.455, 0.250 |
| 0.6 to 0.8 | empty | 2, 0.738, 0.500 | 1, 0.750, 1.000 |
| 0.8 to 1.0 | empty | 7, 0.981, 0.857 | 6, 0.916, 1.000 |

XGBoost's probabilities run only from 0.051 to 0.464, and look too cautious in both
directions. Logistic regression can be confident and wrong: it gave market `541466` 0.926,
and the result was NO. Most bins hold only a few markets, so these are hints.

**XGBoost feature importance**, as average gain and number of splits:

| Feature | Average gain | Splits |
|---|---|---|
| `last_price` | 6.88 | 25 |
| `rolling_mean_7` | 6.17 | 5 |
| `rolling_mean_3` | 4.99 | 16 |
| `rolling_std_7` | 2.22 | 3 |
| `rolling_std_3` | 2.05 | 1 |

The other four predictors are not used. **Importance does not imply causation.** It shows
what these trees used on the training rows, not what makes a market resolve YES. The last
price and the rolling means are almost the same, so their order means little.

**Limits of this evidence**

- **Small sample.** There are only 11 YES markets. Markets of one event depend on each
  other, so 12 events hold less independent evidence than 113 markets suggest.
- **Class imbalance.** 90.3% of the markets are NO, so always answering NO already scores
  0.903 accuracy.
- **Selection on validation.** XGBoost was selected from four candidates using these same
  rows, so its results may be optimistically biased. The size of any bias is unknown.
- **Preliminary split, not a live backtest.** Only 1 of 96 training markets had closed when
  validation begins, so a live model could not have learned from the rest yet.
- These results describe these markets only. They do not show how either model would
  perform on future markets.

**Files.** The script is `scripts/evaluate_validation.py`, and its tests are in
`tests/test_evaluate_validation.py`. Each run writes `validation_diagnostics.json` and
`manifest.json` to a new folder, `artifacts/evaluation/<run>/`, which is not in Git.

### 2026-12-27: Day 10 — PyTorch model

`app/models/pytorch_model.py` trains two neural networks on the training rows, and selects
one on validation. **The market price is better than the selected network on all four
metrics.**

| | Run |
|---|---|
| PyTorch | `20261227T165023_648449Z` |
| Dataset | `20261225T212308_097985Z` (training and validation only) |
| XGBoost, for comparison | `20261226T171911_146397Z` |

**How it works.** The nine input features pass through layers of weighted sums, with ReLU
activation functions between the hidden layers. ReLU replaces negative activations with
zero. The final layer produces a logit, which is converted into a YES probability using
sigmoid. In every epoch, all training rows are predicted and each weight is moved a little
to reduce the error.

**Settings.** PyTorch 2.16.0+cpu on the CPU with one thread, seed 42. `StandardScaler` fitted
on the training rows only, and saved with the weights. `BCEWithLogitsLoss` without
`pos_weight`. Adam with learning rate 0.001 and weight decay 0.01. All training rows in one
batch. At most 500 epochs; training stops after 50 without a lower validation log loss, and
the best epoch is restored. The threshold is 0.5.

**Selection rule:** lowest validation Brier score, then log loss, then fewer parameters.

**The two candidates**

| Network | Parameters | Best epoch | Epochs run | Validation Brier | Validation log loss |
|---|---|---|---|---|---|
| **9 → 64 → 32 → 1** (selected) | 2,753 | 127 | 177 | **0.0413** | **0.1228** |
| 9 → 8 → 1 | 89 | 500 | 500 | 0.0446 | 0.1349 |

The small network was at its best in the last epoch allowed, so it may not have finished
learning.

**Training results**, on the 96 rows that the networks learned from (13 YES). They describe
the fit, and are not evidence of quality on other markets:

| Training | 9 → 64 → 32 → 1 | 9 → 8 → 1 |
|---|---|---|
| Accuracy | 0.9167 | 0.9271 |
| Brier score | 0.0545 | 0.0569 |
| Log loss | 0.1901 | 0.1957 |
| ROC-AUC | 0.9666 | 0.9629 |

**Validation results** of the selected network (113 markets, 11 YES, 102 NO):

| Validation | PyTorch | XGBoost | Logistic regression | Market price |
|---|---|---|---|---|
| Accuracy | 0.9292 | 0.9027 | 0.9381 | 0.9646 |
| Brier score | 0.0413 | 0.0444 | 0.0547 | 0.0264 |
| Log loss | 0.1228 | 0.1635 | 0.1904 | 0.0899 |
| ROC-AUC | 0.9804 | 0.9643 | 0.9180 | 0.9875 |

- PyTorch is better than XGBoost on all four metrics.
- PyTorch is better than logistic regression on Brier score, log loss and ROC-AUC, but not
  on accuracy.
- The market price is better than PyTorch on all four metrics.
- PyTorch answers YES for 9 markets. Always answering NO scores 0.9027 accuracy.

**Limits of this evidence**

- **Risk of overfitting.** The selected network has 2,753 parameters and only 96 training
  rows, so it may not generalize to new markets. Its validation scores are better than its
  training scores, but that does not remove the risk: the two periods hold different
  markets, and validation was used to choose the network.
- **Validation was used twice,** for early stopping and for choosing the candidate. The
  results may be optimistically biased. The size of any bias is unknown.
- **No test result.** The test partition was not opened, fingerprinted, scored or used in
  this experiment, so there is no independent evidence of performance.
- **Preliminary split, not a live backtest.** Training labels may not have been available at
  the validation prediction times.
- **Small sample.** With 11 YES markets from 12 events, differences between the models are
  uncertain.
- **Model training used CPU.** CUDA performance was benchmarked separately on Kaggle on Day 11; the benchmark did not change these model results.
- This is a research model. It is not ready for real use.

**Files.** Each run is in `artifacts/pytorch/<run>/`, which is not in Git: `model.pt`,
`model_config.json`, `candidates.json`, `training_history.json`, `validation_metrics.json`
and `manifest.json`. The tests are in `tests/test_pytorch_model.py`. The run was made before
its code was committed, so its manifest says that the code does not match a commit. The
fingerprint of the module is recorded there instead.

### 2026-12-27: Day 11 — PyTorch GPU benchmark

- Ran a separate PyTorch GPU benchmark on Kaggle.
- Documented the CPU and GPU benchmark results and the benchmark methodology.
- The benchmark was for performance comparison only. The current 498-market dataset was not used to train or evaluate a GPU model.
- Benchmark artifacts are preserved locally under `artifacts/pytorch_kaggle_benchmark/`.

### 2026-12-27: Day 12 — Data quality and chronological split

**Expanded historical coverage.**

- Added a complete closed-market collection for May 24–31, 2025.
- Combined it with the existing June 1–8 collection.
- Preprocessing retained 2,695 unique resolved markets across 914 events before price-history eligibility checks.
- The final price-history dataset contains 498 usable markets from 69 events, covering scheduled end dates from May 24 to June 8, 2025.

**Price-history collection.**

- Retrieved price histories for 547 eligible markets.
- 498 markets had usable histories and verified labels.
- Collected 33,045 price points; 25,039 were retained after filtering.
- All 20 API cross-checks passed. These checks compared selected price histories with the corresponding `as_of` responses; they do not independently validate every market.
- No stale markets or collection failures were reported.

**Feature engineering and missing values.**

- Built 498 feature rows across 69 events.
- Kept seven base predictors: `last_price`, `price_change_24h`, `rolling_mean_3`, `rolling_mean_7`, `rolling_std_3`, `rolling_std_7` and `price_points`.
- Five price-history features can be missing when insufficient history is available.
- Updated dataset preparation to impute these five features using medians calculated from training rows only, with a separate missing-value indicator for each.
- Removed `price_history_days` because it duplicates information in `price_points`.

**New chronological research split.**

| Partition | Markets | Events | YES | NO |
|---|---:|---:|---:|---:|
| Training | 358 | 51 | 65 | 293 |
| Validation | 105 | 10 | 9 | 96 |
| Test | 35 | 8 | 8 | 27 |
| **Total** | **498** | **69** | **82** | **416** |

Events remain grouped within one partition, and the split is chronological without shuffling.

**Label-availability limitation.**

- At the start of validation, 216 of 358 training markets had closed.
- At the start of test, none of the 105 validation markets had closed.
- These are upper-bound indicators, not proof that labels were available at those times.
- Investigation of Gamma and Data API responses found no reliable historical timestamp showing when each final label first became available.
- `closedTime`, `umaEndDate` and `updatedAt` do not establish that exact availability time.
- The new split is preliminary research data, not a realistic live backtest.

**Validation and provenance.**

- Updated dataset-preparation, baseline and PyTorch tests for the 12-predictor dataset schema.
- Full test suite: 847 passed, 1 skipped.
- One Starlette deprecation warning remains; it did not cause a test failure.
- The dataset run records input/output fingerprints, code fingerprints, split counts and training-only imputation values.
- No models were trained or evaluated on the new dataset. The test partition remains unused for Day 12 model development.

### 2026-12-31: Step 2A, prices and model roles in SQLite

`app/api/import_prices.py` adds two tables to the 463 markets that `app/api/import_data.py`
had imported. The import was run once, and a second one is refused.

| Table | Rows | Content |
|---|---:|---|
| `markets` | 463 | Training and validation markets of the Day 12 dataset (358 + 105) |
| `market_prices` | 22,530 | Prices that were available at each market's prediction time |
| `market_model_roles` | 463 | How the three saved models used each market |

- Test markets are not in the database. The import never opens the test partition, labels or
  test results.
- Everything is saved in one transaction, and only if the counts match, no price is later than
  its prediction time, and each market's latest price equals its `last_price`.

**Roles.** The saved models come from the older dataset, `20261225T212308_097985Z`. No model
has learned from all 463 markets.

| Role | Markets | Prediction dates (UTC) | Meaning |
|---|---:|---|---|
| `training` | 96 | 25-26 May 2025 | The saved models learned from them |
| `validation` | 105 | 27 May 2025 | Used to evaluate the models, and to select XGBoost and PyTorch |
| `unused` | 262 | 17-23 May 2025 | Not used by the saved models |

- **Unused markets are not a forward test.** They come before the training markets, so results on
  them would not show how the models work on later markets.
- **A role is not a partition.** `markets.partition` describes the Day 12 dataset, where all 262
  unused markets are labelled `train`.

### 2026-12-31: Step 2B, market and diagnostics endpoints

| Endpoint | Service | Source |
|---|---|---|
| `GET /markets/{market_id}` | `app/api/market_service.py` | SQLite |
| `GET /markets/{market_id}/prices` | `app/api/market_service.py` | SQLite |
| `GET /diagnostics` | `app/api/diagnostics_service.py` | Saved files in `artifacts/`; no database |

Routes in `app/main.py` only call a service and turn its errors into HTTP statuses. The four
earlier endpoints did not change. The README describes all seven.

**Which markets the diagnostics cover.** They describe the older dataset: 96 training markets,
and 113 validation markets from 12 events (11 YES, 102 NO). **These 113 are not the same set as
the 105 validation markets in SQLite.** The 105 are part of the 113; the other 8 are not in
SQLite, which holds only the training and validation markets of the Day 12 dataset. So the
results in `/metrics` and `/diagnostics` cannot be recalculated from the database.

**Fixed files.** Run IDs and file names are written in the code. Folders are never listed,
because the logistic regression folder also holds test results.

| Run | Files read, besides `manifest.json` |
|---|---|
| `evaluation/20261227T154525_974875Z` | `validation_diagnostics.json` |
| `baseline/20261225T215024_780040Z` | `model_config.json` (coefficients and number of training rows) |
| `pytorch/20261227T165023_648449Z` | `model_config.json`, `training_history.json` |

**Checks.** Each run must be complete, and have the expected run ID, dataset and partition
settings. Each file must match the fingerprint in its manifest, and the evaluation file must say
`validation`. If any check fails, the client gets a 503 with a general message, and the reason
goes to the server log.

**Tests.** Full suite: 1,128 passed, 1 skipped (it needs a CUDA GPU).

**What the dashboard must take into account**

- Show `model_role` next to each prediction. For `training` markets, a good prediction is not
  evidence of quality.
- Do not present the 113 evaluated markets and the 105 in SQLite as one set.
- PyTorch has no confusion matrix, precision, recall, F1, calibration or feature importance.
  These were never calculated, and are listed under `unavailable`.
- ROC curves cannot be drawn, because validation predictions of single markets were not saved.
- Calibration bins are small, so show their counts. Coefficients and XGBoost's gain cannot be
  compared with each other.
- `/predict` returns 422 for 24 markets with one or two prices. For 41 others it fills in missing
  values and returns a `warning`. All 24, and 40 of the 41, are `unused`.
- `/markets` and `/predict` return UTC times without `Z`; the two new market endpoints include it.
- `/markets` has no search or filter, and returns at most 100 markets per request.
- Names, descriptions and tags were collected after the markets ended, so they may differ from
  what was visible at prediction time.
- The data is historical, and there are no live prices. A newly trained model needs its run IDs
  changed in the code.

### Known risks

- We only see today's `end_date`; a historical edit could shift the assumed prediction time.
- Historical label-availability timestamps are unavailable. `closedTime`, `umaEndDate` and `updatedAt` do not prove when a label became observable.
- The 498 usable markets come from only 69 events, so independent event-level evidence remains limited.
- The current split is preliminary, not a realistic live backtest. By validation start, 216/358 training markets had closed; by test start, 0/105 validation markets had closed. These are upper-bound indicators, not verified label availability.
- The current dataset has not been used for model training or evaluation. Keep its test partition untouched during development.
- Historical model test results were already examined on the older 236-market dataset; do not treat them as fresh evidence or rerun them.
- Price-history points are effectively around 12 hours apart; requesting 3-hour buckets does not guarantee 3-hour observations.
- Only markets with verified resolved YES/NO outcomes are included.
- The 20 price-history cross-checks passed, but they are spot checks, not independent validation of every record.
- A last bucket equal to payout may be ambiguous and is dropped; none were observed in this run.
- Older datasets may be unreproducible if raw inputs or code are missing. The `data/` directory is not in Git and needs backups.

## Next steps

1. Build the Streamlit dashboard on top of the API.
2. Settle the questions that are still open above: data license, prediction horizon, Python
   version, project location and label-availability timestamps.
3. Pin dependency versions in `requirements.txt` once the Python version is settled.
