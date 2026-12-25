# PredictX

A machine learning prediction application with an API and an interactive
dashboard.

> **Status:** the data pipeline works. It collects resolved Polymarket markets and
> their earlier prices. Models, API and dashboard are planned, not yet implemented.

## Architecture

```text
Polymarket APIs
   |
   v
collect_markets -> preprocess -> collect_price_history -> build_features
   |                  |                |                       |
raw/markets      market_tables    prices + labels           features
                                                               |
                               planned: models -> API -> dashboard
```

1. **Collect markets:** save every API response unchanged.
2. **Preprocess:** leave out failed, partial or damaged runs, then clean the markets
   and record a winner only where the result is verified.
3. **Collect prices:** keep only prices from before each market's prediction time,
   and confirm each label against the on-chain payout.
4. **Build features:** calculate the model inputs and stop on any invalid row.
   Labels stay in a separate file.

Planned next: a baseline model compared with XGBoost and PyTorch, a FastAPI service
that stores predictions in SQLite, and a Streamlit dashboard.

## Tech stack

| Area | Tools |
|---|---|
| Data | Pandas, NumPy |
| Machine learning | Scikit-learn, XGBoost, PyTorch |
| Backend | FastAPI, SQLite, SQLAlchemy |
| Dashboard | Streamlit, Plotly |
| Testing | Pytest |
| GPU training | Kaggle |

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
.\.venv\Scripts\python.exe -m app.data.collect_markets --closed --all --end-date-min 2025-06-01 --end-date-max 2025-06-08

# 2. Clean and label them
.\.venv\Scripts\python.exe -m app.data.preprocess

# 3. Download their price histories (uses the network)...
.\.venv\Scripts\python.exe -m app.data.collect_price_history

# ...or reprocess an earlier download, offline
.\.venv\Scripts\python.exe -m app.data.collect_price_history --rebuild <run_id>

# 4. Build the model inputs
.\.venv\Scripts\python.exe -m app.features.build_features

# Check whether a run's files, inputs and code are unchanged
.\.venv\Scripts\python.exe -m app.provenance data/processed/features/<run_id>
```

Every run writes to a new folder and never overwrites an earlier one. Its
`manifest.json` records the code version, settings, and fingerprints of its inputs
and outputs.

## Current limitations

- **The dataset is small.** It covers one week in June 2025: 236 usable markets from
  33 events, of which 30 resolved YES. No model has been trained.
- **Known leaks are removed, but others cannot be ruled out.** For example, the API
  shows only today's version of a market's end date, which sets the prediction time.
- **Prices are coarse.** For these markets they are 12 hours apart, and the API does
  not document exactly when in that window a price was seen.
- **Only resolved markets are included**, so the data does not represent all markets.
- **Old datasets are not always reproducible.** Rebuilding needs the original raw
  files, which are not in Git, and runs made before provenance was added did not
  record their inputs.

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
tests/          Automated tests
```
