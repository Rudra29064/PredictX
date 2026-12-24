# PredictX

A machine learning prediction application with an API and an interactive
dashboard.

> **Status:** Phase 1, project setup. Models, API and dashboard are planned and
> not yet implemented.

## Planned architecture

1. **Data and features:** load, clean and transform the dataset.
2. **Models:** train a baseline, then compare it with XGBoost and PyTorch.
3. **API:** serve predictions with FastAPI and store them in SQLite.
4. **Dashboard:** show predictions and model performance in Streamlit.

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

## Project structure

```text
app/
  api/          FastAPI service
  dashboard/    Streamlit interface
  data/         Data loading and cleaning
  features/     Feature engineering
  models/       Training and prediction
artifacts/      Trained models (not committed)
data/           Raw and processed data (not committed)
docs/           Documentation
notebooks/      Experiments
scripts/        Command-line scripts
tests/          Automated tests
```
