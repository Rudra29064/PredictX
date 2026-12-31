# PredictX: project guide for Claude Code

## Project

PredictX is a quantitative prediction research application, built as a 17-day,
resume-ready MVP. It evaluates saved models against market-implied probabilities,
and exposes historical predictions, prices and diagnostics through an API and a
planned dashboard.

- **Prediction target:** the probability that a Polymarket market resolves YES.
- **Problem type:** binary classification.
- **Data source:** historical Polymarket market metadata and price history, from
  the Gamma API and the Data API.
- **Prediction horizon:** seven days before the scheduled market end. This is the
  current implementation, and may be reconsidered.
- **Evaluation:** accuracy, Brier score, log loss and ROC-AUC, compared with the
  market-implied probability baseline.

Some questions are still open; `PROJECT_NOTES.md` lists them. Do not assume an
answer to anything that is undecided; ask.

**Current state:** the data pipeline, three models and the API exist. The
dashboard does not exist yet. See `PROJECT_NOTES.md`.

## Working with the developer

- The developer is beginner-to-intermediate. Explain what a component does and
  why it is needed before implementing it.
- Explain commands before or as they are run.
- Do only what the current phase asks for. Suggest extras; do not build them.
- Prefer simple, readable code over clever abstractions.

## Environment

- Windows 11, PowerShell, VS Code, 16 GB RAM. No local NVIDIA GPU is assumed.
- The virtual environment is `.venv`. Call its Python directly so that the
  global Python is never used by accident.
- `.venv` currently runs Python 3.15, although 3.11 was the original plan.
  See `PROJECT_NOTES.md`.
- GPU training runs on Kaggle. Everything else must run locally on a CPU.

```powershell
# Install dependencies
.\.venv\Scripts\python.exe -m pip install -r requirements.txt

# Run all tests
.\.venv\Scripts\python.exe -m pytest

# Run one test file
.\.venv\Scripts\python.exe -m pytest tests/test_environment.py
```

## Architecture (planned)

```text
data source -> app/data -> app/features -> app/models -> artifacts/
                                                             |
                      app/dashboard  --HTTP-->  app/api  <---+
                                                   |
                                                 SQLite
```

| Path | Responsibility |
|---|---|
| `app/data/` | Load, validate and clean data |
| `app/features/` | Turn clean data into model inputs |
| `app/models/` | Train, evaluate, save and load models |
| `app/api/` | FastAPI service that returns predictions |
| `app/dashboard/` | Streamlit interface with Plotly charts |
| `data/raw/`, `data/processed/` | Original and cleaned data (not in git) |
| `artifacts/` | Trained models and metrics (not in git) |
| `notebooks/` | Exploration and Kaggle GPU experiments |
| `scripts/` | Command-line entry points, such as training |
| `tests/` | Pytest tests |
| `docs/` | Longer documentation |

Boundaries:

- The dashboard gets predictions from the API. It does not load models itself.
- Training and prediction share the same code in `app/features/`.
- API routes stay thin; logic belongs in the other `app/` packages.
- Reusable notebook code moves into `app/`.

## Machine learning rules

- Split the data before fitting scalers, encoders or feature selection.
- If the data is ordered in time, split by time, never randomly.
- Start with a simple baseline. Every later model is compared against it.
- Use the test set only for final evaluation, not for tuning.
- Set random seeds, and record the metrics and settings of each experiment.
- Never invent or overstate results in code, docs or the README.
- PyTorch code selects its device at runtime and must also work on a CPU.
- Kaggle and local package versions may differ. Save PyTorch models as a
  `state_dict` and XGBoost models with `save_model`, not as pickles.

## Code rules

- Use type hints on function signatures, and docstrings where the purpose is
  not obvious from the name.
- Build paths with `pathlib`, relative to the project root.
- Keep secrets in `.env`, and never commit them.
- Treat `data/raw/` as read-only.
- Add tests with new logic, and run the tests before calling work complete.
- Add a dependency to `requirements.txt` only when code needs it.
- Record significant decisions in `PROJECT_NOTES.md`.
