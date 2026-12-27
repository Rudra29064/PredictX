# PredictX

A machine learning prediction application with an API and an interactive
dashboard.

> **Status:** the data pipeline works and currently contains 498 usable markets
> from 69 events, with historical price features and verified labels.
> Logistic regression, XGBoost and PyTorch models have been trained on an
> earlier, smaller dataset. None beat the market-price baseline on validation.
> Day 12 expanded the dataset and improved chronological splitting and
> missing-value handling. The new dataset has not been used for model
> evaluation. The API and dashboard are planned, not yet implemented.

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

                                                   planned: API -> dashboard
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

Planned next: a FastAPI service that stores predictions in SQLite, and a Streamlit dashboard.

## Tech stack

| Area | Tools |
|---|---|
| Data | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, PyTorch |
| Backend | FastAPI, SQLite, SQLAlchemy |
| Dashboard | Streamlit, Plotly |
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
  dashboard/    Streamlit interface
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
