# PredictX

A machine learning prediction application with an API and an interactive
dashboard.

> **Status:** the data pipeline works and currently contains 498 usable markets
> from 69 events, with historical price features and verified labels.
> Logistic regression, XGBoost and PyTorch models have been trained on an
> earlier, smaller dataset. None beat the market-price baseline on validation.
> Day 12 expanded the dataset and improved chronological splitting and
> missing-value handling. The new dataset has not been used for model
> evaluation. A local FastAPI service returns historical markets, prices,
> predictions and validation results. The dashboard is planned, not yet
> implemented.

## Architecture

```text
Polymarket APIs
   |
   v
collect_markets -> preprocess -> collect_price_history -> build_features
   |                  |                |                       |
raw/markets      market_tables    prices + labels           features
                                                               |
                                                               v
                                                        prepare_dataset
                                                               |
                                         +---------------------+---------------------+
                                         |                     |                     |
                                         v                     v                     v
                               Logistic Regression         XGBoost               PyTorch

Saved models, their validation results and SQLite -> API -> dashboard (planned)
```

1. **Collect markets:** save every API response unchanged.
2. **Preprocess:** leave out failed, partial or damaged runs, then clean the markets
   and record a winner only where the result is verified.
3. **Collect prices:** keep only prices from before each market's prediction time,
   and confirm each label against the on-chain payout.
4. **Build features:** calculate the model inputs and stop on any invalid row.
   Labels stay in a separate file.
5. **Prepare the dataset:** join features with labels, and split by time into training,
   validation and test without dividing any event.
6. **Baseline model:** train logistic regression and compare it with the market price.
7. **XGBoost:** train four settings and select one on validation. Its one final test has not
   been run.
8. **Validation diagnostics (Day 9):** examine the errors, calibration and feature
   importance of the saved models, without training or tuning anything.
9. **PyTorch (Day 10):** train two small neural networks on the CPU, and select one on
   validation. The test set was not used.
10. **API:** serve historical markets and prices from SQLite, predictions of the saved models,
    and their validation results. Predictions are calculated on request and not stored.

Planned next: a Streamlit dashboard.

## Tech stack

| Area | Tools |
|---|---|
| Data | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, PyTorch |
| Backend | FastAPI, SQLite, SQLAlchemy |
| Dashboard (planned) | Streamlit, Plotly |
| Testing | Pytest |
| GPU benchmarking | Kaggle |

## Setup (Windows PowerShell)

Developed on Python 3.15. Run these commands from the project folder:

```powershell
# Create an isolated Python environment
python -m venv .venv

# Install the dependencies into it
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Check that everything works
.\.venv\Scripts\python.exe -m pytest
```

## Running the data pipeline

```powershell
# 1. Download closed markets by scheduled end date (uses the network)
.\.venv\Scripts\python.exe -m app.data.collect_markets --closed --all --end-date-min 2025-05-24 --end-date-max 2025-05-31

.\.venv\Scripts\python.exe -m app.data.collect_markets --closed --all --end-date-min 2025-06-01 --end-date-max 2025-06-08

# 2. Clean and label them
.\.venv\Scripts\python.exe -m app.data.preprocess

# 3. Download their price histories (uses the network)...
.\.venv\Scripts\python.exe -m app.data.collect_price_history

# ...or reprocess an earlier download, offline
.\.venv\Scripts\python.exe -m app.data.collect_price_history --rebuild <run_id>

# 4. Build the model inputs
.\.venv\Scripts\python.exe -m app.features.build_features

# 5. Split into training, validation and test
.\.venv\Scripts\python.exe -m app.models.prepare_dataset

# 6. Train the baseline and score it on validation
.\.venv\Scripts\python.exe -m app.models.baseline

# 7. Train four XGBoost models and select one on validation
.\.venv\Scripts\python.exe -m app.models.xgboost_model

# 8. Examine the saved models on validation (the run IDs are fixed in the script)
.\.venv\Scripts\python.exe -m scripts.evaluate_validation

# 9. Train two PyTorch networks and select one on validation (fixed run IDs, CPU)
# PyTorch GPU performance was benchmarked separately on Kaggle
.\.venv\Scripts\python.exe -m app.models.pytorch_model

# Check whether a run's files, inputs and code are unchanged
.\.venv\Scripts\python.exe -m app.provenance data/processed/features/<run_id>
```

Every run writes to a new folder and never overwrites an earlier one. Its
`manifest.json` records the code version, settings, and fingerprints of its inputs
and outputs.

## Running the API

Run these commands from the project folder. The API needs two things that are not in Git:
the three saved models in `artifacts/`, without which it does not start, and the database
`data/processed/predictx.db`.

```powershell
# Start the API. It creates missing database tables, but imports no data
.\.venv\Scripts\python.exe -m uvicorn app.main:app
```

It runs at `http://127.0.0.1:8000`, with interactive documentation at `/docs`. Press Ctrl+C
to stop it.

To fill an empty database, start the API once so that the tables exist, stop it, and run both
imports in this order. They read fixed local runs in `data/processed/`, and refuse to import
into tables that already hold records.

```powershell
.\.venv\Scripts\python.exe -m app.api.import_data
.\.venv\Scripts\python.exe -m app.api.import_prices
```

### Endpoints

| Method and path | Purpose | Important response fields |
|---|---|---|
| `GET /health` | Shows whether the API can be used | `status` (`healthy`, `degraded` or `unavailable`), `models_loaded`, `markets_available` |
| `GET /markets` | Lists markets in pages: `limit` (1-100, default 20) and `offset` | `total`, `markets[]` with `market_id`, `question`, `end_date`, `partition` |
| `GET /markets/{market_id}` | Details of one market | `question`, `description`, `tags`, `model_role`, `model_role_note`, `features` |
| `GET /markets/{market_id}/prices` | YES prices known at prediction time, from old to new | `prediction_time`, `count`, `points[]` with `observed_at`, `available_at`, `price` |
| `GET /predict/{market_id}` | Prediction of one saved model: `model` is `logistic_regression` (default), `xgboost` or `pytorch` | `probability_yes`, `predicted_yes`, `market_implied_probability`, `imputed_features`, `warning` |
| `GET /metrics` | Validation scores of the models and the market price | `models[]` and `market_price_baseline` with `accuracy`, `brier_score`, `log_loss`, `roc_auc`; `evaluation_caveats` |
| `GET /diagnostics` | Saved validation details behind those scores | `approaches[]` with `confusion_matrix`, `calibration`, `unavailable`; `logistic_coefficients`, `xgboost_importance`, `pytorch_training`, `caveats` |

- `model_role` says how the saved models used a market: `training`, `validation` or `unused`.
  It differs from `partition`, which is the market's place in the newer dataset.
- In `/diagnostics`, `unavailable` lists what was never calculated. A `null` precision that is
  not listed there means that the model never answered YES.
- All times are UTC. Those in `/markets/{market_id}` and `/markets/{market_id}/prices` end in
  `Z`; those in `/markets` and `/predict` have no time zone mark.
- No endpoint returns the actual outcome of a market.

### Example requests

```powershell
$api = "http://127.0.0.1:8000"

# Market details
Invoke-RestMethod "$api/markets/534189"

# Historical prices
(Invoke-RestMethod "$api/markets/534189/prices").points

# Prediction of one model
Invoke-RestMethod "$api/predict/534189?model=xgboost"

# Validation scores
(Invoke-RestMethod "$api/metrics").models

# Validation diagnostics, as JSON
Invoke-RestMethod "$api/diagnostics" | ConvertTo-Json -Depth 10
```

### Errors

| Status | When |
|---|---|
| 404 | The market does not exist, or `/predict` finds no feature record for it |
| 422 | `limit` or `offset` is out of range, the model name is unknown, or the market has too few prices for a prediction |
| 503 | No prices have been imported at all, or the saved metrics or diagnostics are missing or invalid |

Two cases are not errors: `/health` always answers 200, so read its `status`, and a market
without prices gives 200 with `count: 0`.

### What the API data can and cannot show

- **It is historical.** The database holds 463 resolved markets with scheduled end dates from
  May 24 to June 3, 2025. There are no live prices, and predictions are for a fixed moment in
  the past, 7 days before each end date.
- **The models did not learn from all 463 markets.** They learned from 96 markets of the earlier
  dataset. Of the markets in the database, 96 are `training`, 105 `validation` and 262 `unused`.
- **Unused markets are not a forward test.** Their prediction times are earlier than those of the
  training markets.
- **Scores cover 113 validation markets, of which 105 are in the database.** They are validation
  results, not final test results, and no model beats the market price.
- **24 markets cannot be predicted** (422), because they have only one or two prices. For 41
  others, missing values are replaced with training medians, and `warning` says so.

## Historical model results (earlier 236-market dataset)

The models are compared with the market's own forecast (probability of YES = last price).
Lower is better for Brier score and log loss.

| Validation: 113 markets, 11 YES | PyTorch | XGBoost | Logistic regression | Market price |
|---|---|---|---|---|
| Accuracy | 0.929 | 0.903 | 0.938 | **0.965** |
| Brier score | 0.041 | 0.044 | 0.055 | **0.026** |
| Log loss | 0.123 | 0.164 | 0.190 | **0.090** |
| ROC-AUC | 0.980 | 0.964 | 0.918 | **0.988** |

The market price is better than every model on all four metrics. PyTorch is better than
XGBoost on all four, and better than logistic regression on all except accuracy.

The PyTorch network has 2,753 parameters but learned from only 96 markets, so it may be
overfitted and may not work as well on new markets. Validation was used both to stop its
training and to choose it from two candidates, so its results may be optimistically biased
by an unknown amount. It has not been scored on the test set.

XGBoost was selected from four candidates using these same validation rows, so its reported
validation performance may be optimistically biased. It answers NO for every market, which
alone gives 0.903 accuracy. Its final test has not been run.

See [Model evaluation on validation](docs/model_evaluation.md) for confusion matrices,
calibration, feature importance and limitations of the XGBoost and logistic regression
models.

| Final test: 27 markets, 6 YES | Logistic regression | Market price |
|---|---|---|
| Accuracy | 0.815 | **0.926** |
| Brier score | 0.111 | **0.060** |
| Log loss | 0.890 | **0.199** |
| ROC-AUC | 0.929 | **0.968** |

The market price was better on every metric. Always answering NO
scores 0.778 accuracy here. The test set is too small to draw general conclusions. It was
scored once; `--final-test` exists so that it is not used by accident.

## Current limitations

- **The dataset is still small.** It currently contains 498 usable markets from 69 events, covering scheduled market end dates from May 24 to June 8, 2025. The dataset has 82 YES labels and 416 NO labels.
- **The chronological split is preliminary, not a realistic live backtest.** Training contains 358 markets from 51 events, validation contains 105 markets from 10 events, and test contains 35 markets from 8 events. At the start of validation, only 216 of 358 training markets had closed. At the start of test, none of the 105 validation markets had closed.
- **Actual label availability is unknown.** A market's `closedTime`, `umaEndDate`, or `updatedAt` does not reliably establish when its final label first became available. The current split therefore cannot establish historical live-trading performance.
- **The new dataset has not been evaluated with models.** Existing model results above come from an earlier, smaller dataset. The current test partition must remain unused during model development.
- **Known leakage risks are reduced, but others cannot be ruled out.** For example, the API exposes today's version of a market's end date, which is used to determine the prediction time.
- **Prices are coarse.** The collected price history is effectively around 12 hours apart. The API request asks for 3-hour buckets, but the pipeline assumes a maximum price age of 12 hours.
- **Only resolved markets are included**, so the dataset does not represent all markets.
- **Old datasets are not always reproducible.** Rebuilding needs the original raw files, which are not in Git, and runs made before provenance was added did not record their inputs.

See [PROJECT_NOTES.md](PROJECT_NOTES.md) for the decisions and evidence.
## Project structure

```text
app/
  api/          FastAPI service
  dashboard/    Streamlit interface (planned)
  data/         Data loading and cleaning
  features/     Feature engineering
  models/       Training and prediction
  provenance.py Records and checks what produced each run
artifacts/      Trained models (not committed)
data/           Raw and processed data (not committed)
docs/           Documentation
notebooks/      Experiments
scripts/        Command-line scripts
final_tests/    Record of each used final test (created by the first one; commit it)
tests/          Automated tests
```
