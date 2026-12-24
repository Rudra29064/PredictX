# PredictX project notes

A working log of decisions, open questions and progress.

## Open questions

- [ ] What does PredictX predict, and for whom?
- [ ] Which dataset will it use, and does its license allow this use?
- [ ] Is it regression, classification or forecasting? Which metric defines success?
- [ ] Stay on Python 3.15 or rebuild `.venv` with 3.11?
- [ ] Move the project out of OneDrive? Syncing `.venv` is slow and can lock files.

## Decisions

| Date | Decision | Reason |
|---|---|---|
| 2026-12-24 | Use the existing Python 3.15 `.venv` for now | Python 3.11 is not installed, and all dependencies install on 3.15 |
| 2026-12-24 | Train on Kaggle when a GPU is needed | GPU experiments run remotely |
| 2026-12-24 | Use SQLite for storage | Built into Python; no database server to run |

## Progress

### 2026-12-24: Phase 1, setup

- Inspected the project folder and Python environment.
- Installed `requirements.txt` into `.venv`, which previously held only pip.
- Wrote `CLAUDE.md`, `README.md` and these notes.
- Added `tests/test_environment.py` to check the environment.
- Added the `.gitkeep` files that `.gitignore` refers to.

## Next steps

1. Answer the open questions about the prediction target and dataset.
2. Make the first git commit.
3. Pin dependency versions in `requirements.txt` once the Python version is settled.
