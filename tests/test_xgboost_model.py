"""Tests for the XGBoost model. All data here is made up; the real test set is not used."""

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app import provenance
from app.models import baseline as bl
from app.models import prepare_dataset as prep
from app.models import xgboost_model as xm
from tests.test_baseline import Dataset, change_manifest, make_partition, read


class Project(Dataset):
    """A dataset with a trained baseline, in a temporary folder."""

    def __init__(self, folder: Path) -> None:
        super().__init__(folder)
        self.xgboost = folder / "xgboost"
        self.final = folder / "final"

    def prepare(self, run_id: str = "d1") -> None:
        self.save(run_id)
        self.run(run_id, final_test=False)

    def select(self, dataset_run: str | None = None, baseline_run: str | None = None) -> Path:
        return xm.run_selection(dataset_run, baseline_run, self.datasets, self.out, self.xgboost)

    def test(self, selection_run: str, final: Path | None = None) -> Path:
        folders = (self.datasets, self.out, self.xgboost, final or self.final)
        return xm.run_final_test(selection_run, *folders)


@pytest.fixture(autouse=True)
def records(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Keep every test away from the project's real records."""
    folder = tmp_path / "records"
    monkeypatch.setattr(xm, "FINAL_TEST_RECORDS", folder)
    return folder


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project(tmp_path)
    project.prepare()
    return project


@pytest.fixture
def selected(project: Project) -> Path:
    return project.select()


# --- Training ---


def test_agreed_candidates_and_settings():
    assert [(c["max_depth"], c["n_estimators"]) for c in xm.CANDIDATES] == [
        (1, 25), (1, 50), (2, 25), (2, 50),
    ]
    assert xm.SHARED_SETTINGS == {
        "learning_rate": 0.05, "min_child_weight": 1, "subsample": 0.8,
        "colsample_bytree": 0.8, "reg_lambda": 5, "objective": "binary:logistic",
        "eval_metric": "logloss", "tree_method": "hist", "device": "cpu", "n_jobs": 1,
        "random_state": 42,
    }


@pytest.mark.parametrize("candidate", xm.CANDIDATES)
def test_settings_reach_the_trained_model(candidate):
    model = xm.train_candidate(make_partition("train"), candidate)
    assert model.get_params().items() >= (xm.SHARED_SETTINGS | candidate).items()
    trees = model.get_booster().trees_to_dataframe()
    assert trees["Tree"].nunique() == candidate["n_estimators"]
    deepest = trees["ID"].str.split("-").str[1].astype(int).max()
    assert deepest <= 2 ** (candidate["max_depth"] + 1) - 2
    assert model.get_booster().feature_names == prep.PREDICTORS


def test_model_without_any_split_is_refused(monkeypatch):
    monkeypatch.setitem(xm.SHARED_SETTINGS, "min_child_weight", 1000)
    with pytest.raises(bl.ModelError, match="learned nothing"):
        xm.train_candidate(make_partition("train"), xm.CANDIDATES[0])


def test_training_needs_both_classes():
    with pytest.raises(bl.ModelError, match="needs both YES and NO"):
        xm.train_candidate(make_partition("train").assign(target=0), xm.CANDIDATES[0])


def test_fit_gets_the_training_rows_and_nothing_else(project, monkeypatch):
    calls = []
    fit = xm.XGBClassifier.fit

    def spy(self: Any, *args: Any, **options: Any) -> Any:
        calls.append((args, options))
        return fit(self, *args, **options)

    monkeypatch.setattr(xm.XGBClassifier, "fit", spy)
    project.select()
    assert len(calls) == 4  # No fifth fit on training plus validation.
    for (features, target), options in calls:
        pd.testing.assert_frame_equal(features, project.tables["train"][prep.PREDICTORS])
        pd.testing.assert_series_equal(target, project.tables["train"]["target"])
        assert options == {}


def test_probability_is_of_yes():
    table = make_partition("train")
    probability = bl.predict_yes(xm.train_candidate(table, xm.CANDIDATES[3]), table)
    assert np.corrcoef(probability, table["last_price"])[0, 1] > 0.5


# --- Selection ---


def result(depth: int, trees: int, brier: float, loss: float) -> dict[str, Any]:
    return {
        "settings": {"max_depth": depth, "n_estimators": trees},
        "validation_metrics": {"brier_score": brier, "log_loss": loss},
    }


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        # The Brier score decides, even against log loss and simplicity.
        ([result(1, 25, 0.20, 0.1), result(2, 50, 0.19, 0.9)], 1),
        # A tiny but real difference is not a tie.
        ([result(1, 25, 0.200001, 0.1), result(2, 50, 0.2, 0.9)], 1),
        # Equal Brier scores: log loss decides.
        ([result(1, 25, 0.2, 0.5), result(2, 50, 0.2 + 1e-15, 0.4)], 1),
        # Only those tied on Brier score take part in the tie-break.
        ([result(1, 25, 0.3, 0.1), result(1, 50, 0.2, 0.5), result(2, 25, 0.2, 0.4)], 2),
        # Everything equal: lower depth first, then fewer trees.
        ([result(2, 25, 0.2, 0.4), result(1, 50, 0.2, 0.4)], 1),
        ([result(1, 50, 0.2, 0.4), result(1, 25, 0.2, 0.4)], 1),
    ],
)
def test_selection_rule(results, expected):
    assert xm.select_candidate(results) == expected


def test_all_candidates_are_saved_and_the_best_is_the_model(project, selected):
    comparison = read(selected, "candidates.json")
    assert [each["settings"] for each in comparison["candidates"]] == xm.CANDIDATES
    chosen = xm.select_candidate(comparison["candidates"])
    assert comparison["selected"] == xm.CANDIDATES[chosen]
    assert read(selected, "model_config.json")["selected"] == xm.CANDIDATES[chosen]

    train, validation = project.tables["train"], project.tables["validation"]
    for candidate, saved in zip(xm.CANDIDATES, comparison["candidates"]):
        probability = bl.predict_yes(xm.train_candidate(train, candidate), validation)
        scores = bl.calculate_metrics(validation["target"], probability)
        assert saved["validation_metrics"] == scores
    report = read(selected, "validation_metrics.json")
    assert (
        report["metrics"]["xgboost"] == comparison["candidates"][chosen]["validation_metrics"]
    )


# --- The test set stays out of the selection ---


def test_selection_never_opens_test_data_or_test_results(project, monkeypatch):
    """Only the fingerprint check, which reads bytes, may touch the test files."""
    project.run("d1", final_test=True)  # A baseline with test results, as in Day 7.
    read_files = []
    read_parquet, read_text = pd.read_parquet, Path.read_text
    monkeypatch.setattr(
        pd, "read_parquet", lambda path: read_files.append(Path(path).name) or read_parquet(path)
    )
    monkeypatch.setattr(
        Path, "read_text", lambda p, *a, **k: read_files.append(p.name) or read_text(p, *a, **k)
    )
    run_dir = project.select()
    assert [name for name in read_files if name.endswith("parquet")] == [
        "train.parquet", "validation.parquet",
    ]
    assert not [name for name in read_files if name.startswith("test")]
    manifest = read(run_dir, "manifest.json")
    assert manifest["test_set_used"] is False
    assert not [name for name in manifest["provenance"]["inputs"] if "test" in Path(name).name]
    assert {path.name for path in run_dir.iterdir()} == {
        "model.json", "model_config.json", "candidates.json", "validation_metrics.json",
        "manifest.json",
    }


def test_test_rows_cannot_change_the_selection(tmp_path):
    outcomes = []
    for name in ("a", "b"):
        project = Project(tmp_path / name)
        if name == "b":
            project.tables["test"]["target"] = 1 - project.tables["test"]["target"]
            project.tables["test"]["last_price"] = 0.5
        project.prepare()
        run_dir = project.select()
        candidates = read(run_dir, "candidates.json")["candidates"]
        outcomes.append(((run_dir / "model.json").read_bytes(), candidates))
    assert outcomes[0] == outcomes[1]


def test_validation_is_read_only_after_training(project, monkeypatch):
    events = []
    load, train = bl.load_partition, xm.train_candidate
    monkeypatch.setattr(bl, "load_partition", lambda *a: events.append(a[2]) or load(*a))
    monkeypatch.setattr(xm, "train_candidate", lambda *a: events.append("fit") or train(*a))
    project.select()
    assert events == ["train", "fit", "fit", "fit", "fit", "validation"]


def test_selection_does_not_use_up_the_final_test(selected, records):
    assert not records.exists()


# --- The Day 7 model ---


def test_day_7_model_is_loaded_and_not_trained(project, monkeypatch):
    monkeypatch.setattr(bl, "train_model", lambda table: pytest.fail("it was trained"))
    report = read(project.select(), "validation_metrics.json")
    (logistic_dir,) = project.out.iterdir()
    saved = read(logistic_dir, "validation_metrics.json")["metrics"]
    for approach in ("logistic_regression", "market_price"):
        assert report["metrics"][approach] == saved[approach]


def test_day_7_model_from_another_dataset_is_refused(project):
    (logistic_dir,) = project.out.iterdir()
    project.save("d2")
    with pytest.raises(bl.ModelError, match="logistic regression .* not made from dataset d2"):
        project.select("d2", logistic_dir.name)


def test_day_7_model_that_gives_other_results_is_refused(project):
    (logistic_dir,) = project.out.iterdir()
    path = logistic_dir / "validation_metrics.json"
    report = read(logistic_dir, path.name)
    report["metrics"]["logistic_regression"]["log_loss"] += 1e-6
    path.write_text(json.dumps(report))
    change_manifest(
        logistic_dir,
        lambda m: m["provenance"]["outputs"].update({path.name: provenance.fingerprint(path)}),
    )
    with pytest.raises(bl.ModelError, match="does not repeat its saved results"):
        project.select()


def test_changed_day_7_file_is_refused(project):
    (logistic_dir,) = project.out.iterdir()
    (logistic_dir / "model.joblib").write_bytes(b"something else")
    with pytest.raises(ValueError, match="changed after it was saved.*model.joblib"):
        project.select()
    assert not project.xgboost.exists()


# --- Reporting ---


def test_comparison_knows_which_direction_is_better():
    ours = {"accuracy": 0.9, "brier_score": 0.1, "log_loss": 0.3, "roc_auc": None}
    theirs = {"accuracy": 0.8, "brier_score": 0.1, "log_loss": 0.2, "roc_auc": 0.8}
    assert xm.compare(ours, theirs) == {
        "accuracy": "better", "brier_score": "tie", "log_loss": "worse", "roc_auc": "undefined",
    }


def test_report_compares_with_both_rivals(selected):
    report = read(selected, "validation_metrics.json")
    assert report["partition"] == "validation"
    assert report["role"].startswith("Validation results")
    assert list(report["metrics"]) == ["xgboost", "logistic_regression", "market_price"]
    for rival, comparison in report["xgboost_compared_with"].items():
        ours, theirs = report["metrics"]["xgboost"], report["metrics"][rival]
        assert comparison == xm.compare(ours, theirs)


# --- Saving and provenance ---


def test_repeated_selection_is_identical_in_a_new_folder(project, selected):
    before = {path: path.read_bytes() for path in selected.iterdir()}
    again = project.select()
    assert again != selected
    assert {path: path.read_bytes() for path in selected.iterdir()} == before
    assert (again / "model.json").read_bytes() == (selected / "model.json").read_bytes()
    first, second = (read(run, "candidates.json")["candidates"] for run in (selected, again))
    assert first == second


def test_reloaded_model_gives_identical_probabilities(project, selected):
    settings = read(selected, "model_config.json")["selected"]
    fresh = xm.train_candidate(project.tables["train"], settings)
    loaded = xm.load_model(selected)
    for table in project.tables.values():
        np.testing.assert_array_equal(bl.predict_yes(loaded, table), bl.predict_yes(fresh, table))


def test_changed_model_is_not_loaded(selected):
    (selected / "model.json").write_text("{}")
    with pytest.raises(ValueError, match="changed after it was saved.*model.json"):
        xm.load_model(selected)


def test_model_from_another_xgboost_is_not_loaded(selected):
    change_manifest(selected, lambda m: m["provenance"]["environment"].update(xgboost="0.1"))
    with pytest.raises(bl.ModelError, match="saved with xgboost 0.1"):
        xm.load_model(selected)


def test_manifest_records_inputs_code_and_versions(selected):
    manifest = read(selected, "manifest.json")
    recorded = manifest["provenance"]
    assert {Path(name).name for name in recorded["inputs"]} == {
        "train.parquet", "validation.parquet", "manifest.json", "model.joblib",
        "validation_metrics.json", "xgboost_model.py", "baseline.py", "prepare_dataset.py",
    }
    assert recorded["random_seed"] == 42
    assert recorded["environment"].keys() >= {"xgboost", "scikit-learn", "numpy"}
    assert set(recorded["outputs"]) == {path.name for path in selected.iterdir()} - {
        "manifest.json"
    }
    assert provenance.rebuild_problems(manifest) == []


@pytest.mark.parametrize(("changes", "matches"), [("", True), ("?? xgboost_model.py", False)])
def test_uncommitted_code_never_counts_as_matching(monkeypatch, changes, matches):
    def git(root: Path, *arguments: str) -> str:
        return changes if arguments[-1].endswith("xgboost_model.py") else ""

    monkeypatch.setattr(provenance, "_git", git)
    recorded = {
        "inputs": {}, "environment": {}, "git": {"commit": "abc", "code_matches_commit": True},
    }
    xm._record_modules(recorded)
    assert recorded["git"]["xgboost_code_matches_commit"] is matches
    assert recorded["git"]["code_matches_commit"] is matches


# --- The final test: once, whatever is renamed ---


def test_final_test_scores_the_frozen_model_without_training(project, selected, monkeypatch):
    model = xm.load_model(selected)
    monkeypatch.setattr(xm.XGBClassifier, "fit", lambda *a, **k: pytest.fail("it was trained"))
    monkeypatch.setattr(bl, "train_model", lambda table: pytest.fail("it was trained"))
    run_dir = project.test(selected.name)
    report, manifest = read(run_dir, "test_metrics.json"), read(run_dir, "manifest.json")
    test = project.tables["test"]
    expected = bl.calculate_metrics(test["target"], bl.predict_yes(model, test))
    assert report["metrics"]["xgboost"] == expected
    assert report["role"].startswith("Final test results")
    assert manifest["test_set_used"] is True
    assert manifest["selection_run"] == selected.name
    assert provenance.rebuild_problems(manifest) == []


def test_second_final_test_is_refused_for_any_output_folder(project, selected, tmp_path):
    project.test(selected.name)
    for final in (None, tmp_path / "elsewhere"):
        with pytest.raises(bl.ModelError, match="already used"):
            project.test(selected.name, final)
    assert len(list(project.final.iterdir())) == 1
    assert not (tmp_path / "elsewhere").exists()


def test_deleting_the_results_does_not_allow_a_second_test(project, selected):
    project.test(selected.name)
    shutil.rmtree(project.final)
    with pytest.raises(bl.ModelError, match="already used"):
        project.test(selected.name)


def test_another_model_on_the_same_dataset_is_refused(project, selected):
    project.test(selected.name)
    with pytest.raises(bl.ModelError, match="already used"):
        project.test(project.select().name)


def test_same_test_markets_in_a_renamed_or_rebuilt_dataset_are_refused(project, selected):
    project.test(selected.name)
    # Another run ID, row order and price: other bytes, but the same markets.
    table = project.tables["test"].iloc[::-1].reset_index(drop=True)
    project.tables["test"] = table.assign(last_price=table["last_price"] * 0.99)
    project.prepare("d2")
    again = project.select("d2")
    assert read(again, "manifest.json")["dataset_run"] == "d2"
    with pytest.raises(bl.ModelError, match="already used"):
        project.test(again.name)


def test_other_test_markets_have_their_own_final_test(project, selected, records):
    project.test(selected.name)
    project.tables["test"]["market_id"] = "new-" + project.tables["test"]["market_id"]
    project.prepare("d2")
    project.test(project.select("d2").name)
    assert len(list(records.iterdir())) == 2


def test_attempt_that_fails_while_scoring_still_counts(project, selected, monkeypatch):
    def fail(*arguments: Any) -> None:
        raise OSError("crashed")

    with monkeypatch.context() as patch:
        patch.setattr(xm, "evaluate", fail)
        with pytest.raises(OSError, match="crashed"):
            project.test(selected.name)
    with pytest.raises(bl.ModelError, match="already used"):
        project.test(selected.name)


def test_test_is_claimed_before_anything_is_scored(project, selected, monkeypatch, records):
    evaluate = xm.evaluate
    seen = []
    monkeypatch.setattr(
        xm, "evaluate", lambda *a: seen.append(len(list(records.iterdir()))) or evaluate(*a)
    )
    project.test(selected.name)
    assert seen == [1]


def test_two_attempts_at_the_same_moment_cannot_both_win(tmp_path):
    record = xm.final_test_record(make_partition("test"))
    xm._claim_final_test(record, {"run_id": "first"})
    with pytest.raises(bl.ModelError, match="already used"):
        xm._claim_final_test(record, {"run_id": "second"})
    assert json.loads(record.read_text())["run_id"] == "first"


def test_failed_check_does_not_use_up_the_final_test(project, selected, records):
    content = (selected / "model.json").read_bytes()
    (selected / "model.json").write_text("{}")
    with pytest.raises(ValueError, match="changed after it was saved"):
        project.test(selected.name)
    assert not records.exists()
    (selected / "model.json").write_bytes(content)
    project.test(selected.name)


def test_partitions_that_share_a_market_with_training_are_refused(project, records):
    for name in ("validation", "test"):
        with pytest.MonkeyPatch.context() as patch:
            selection = project.select().name
            load, shared = bl.load_partition, project.tables["train"].loc[0, "market_id"]

            def overlap(*arguments: Any) -> pd.DataFrame:
                table = load(*arguments)
                if arguments[2] == name:
                    table.loc[0, "market_id"] = shared
                return table

            patch.setattr(bl, "load_partition", overlap)
            with pytest.raises(bl.ModelError, match=f"{name} shares market_id values"):
                project.select() if name == "validation" else project.test(selection)
    assert not records.exists()


def test_real_records_are_in_the_project_and_outside_artifacts(monkeypatch):
    monkeypatch.undo()
    assert xm.FINAL_TEST_RECORDS == provenance.PROJECT_ROOT / "final_tests"


# --- Command line ---


@pytest.fixture
def command(project, monkeypatch):
    """Run the real command on the temporary folders."""
    select, test = xm.run_selection, xm.run_final_test
    folders = (project.datasets, project.out, project.xgboost)
    monkeypatch.setattr(xm, "run_selection", lambda *a: select(*a, *folders))
    monkeypatch.setattr(xm, "run_final_test", lambda run: test(run, *folders, project.final))

    def run(*arguments: str) -> int:
        monkeypatch.setattr("sys.argv", ["xgboost_model", *arguments])
        return xm.main()

    return run


def test_command_selects_and_shows_every_candidate(command, project, capsys):
    assert command("--dataset-run", "d1") == 0
    printed = capsys.readouterr().out
    assert printed.count("selected") == 1
    assert "Validation results" in printed and "Final test results" not in printed
    assert not project.final.exists()


def test_command_refuses_a_second_final_test(selected, command, capsys):
    selection = selected.name
    assert command("--final-test", selection) == 0
    assert "Final test results" in capsys.readouterr().out
    assert command("--final-test", selection) == 1
    assert "XGBoost failed: the final test for these markets was already used" in (
        capsys.readouterr().out
    )


def test_command_refuses_final_test_with_another_dataset(command):
    with pytest.raises(SystemExit):
        command("--final-test", "a", "--dataset-run", "d1")
