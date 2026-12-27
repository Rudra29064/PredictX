"""Tests for the validation diagnostics. All data here is made up."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app import provenance
from app.models import baseline as bl
from app.models import prepare_dataset as prep
from app.models import xgboost_model as xm
from scripts import evaluate_validation as ev
from tests.test_baseline import change_manifest, make_partition, read
from tests.test_xgboost_model import Project


class Runs:
    """A dataset, a baseline and an XGBoost selection in a temporary folder."""

    def __init__(self, folder: Path) -> None:
        self.project = Project(folder)
        self.dataset = self.project.save("d1")
        change_manifest(self.dataset, lambda m: m.update(run_id="d1"))
        # With test results, as in the real Day 7 run.
        self.logistic = self.project.run("d1", final_test=True)
        self.xgboost = self.project.select("d1", self.logistic.name)
        self.out = folder / "evaluation"

    def evaluate(self) -> Path:
        return ev.run_evaluation(self.dataset, self.logistic, self.xgboost, self.out)


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Runs:
    monkeypatch.setattr(xm, "FINAL_TEST_RECORDS", tmp_path / "records")
    return Runs(tmp_path)


def classify(target: list[int], probability: list[float]) -> dict[str, Any]:
    return ev.classification_report(pd.Series(target), np.array(probability))


# --- Confusion matrix, precision, recall and F1 ---


def test_confusion_matrix_names_each_kind_of_answer():
    # 1 YES found, 2 YES missed, 3 false alarms, 4 NO recognised.
    target = [1] + [1] * 2 + [0] * 3 + [0] * 4
    probability = [0.9] + [0.1] * 2 + [0.8] * 3 + [0.2] * 4
    report = classify(target, probability)
    assert report["confusion_matrix"] == {"tn": 4, "fp": 3, "fn": 2, "tp": 1}
    assert report["precision"] == pytest.approx(1 / 4)
    assert report["recall"] == pytest.approx(1 / 3)
    assert report["f1"] == pytest.approx(2 * (1 / 4) * (1 / 3) / (1 / 4 + 1 / 3))


def test_probability_of_exactly_half_is_a_yes():
    assert classify([1, 1], [0.5, 0.49999])["confusion_matrix"] == {
        "tn": 0, "fp": 0, "fn": 1, "tp": 1,
    }


@pytest.mark.parametrize(
    ("target", "probability", "precision", "recall", "f1"),
    [
        ([1, 0], [0.1, 0.1], None, 0, 0),  # Never says YES: no precision.
        ([0, 0], [0.9, 0.1], 0, None, 0),  # There is no YES to find: no recall.
        ([0, 0], [0.1, 0.1], None, None, None),  # Neither.
        ([1, 0], [0.1, 0.9], 0, 0, 0),  # Only wrong answers.
        ([1, 0], [0.9, 0.1], 1, 1, 1),
    ],
)
def test_ratios_without_anything_to_divide_by(target, probability, precision, recall, f1, recwarn):
    report = classify(target, probability)
    assert (report["precision"], report["recall"], report["f1"]) == (precision, recall, f1)
    assert not recwarn.list


# --- Probabilities and calibration ---


def test_probability_summary():
    summary = ev.summarise_probabilities(np.array([0.1, 0.2, 0.5, 0.9, 0.0]))
    assert summary == {
        "minimum": 0.0, "maximum": 0.9, "mean": pytest.approx(0.34), "median": 0.2,
        "at_or_above_threshold": 2,
    }


def test_calibration_averages_and_empty_bins(recwarn):
    table = ev.calibration_table(pd.Series([0, 1, 1]), np.array([0.1, 0.15, 0.9]))
    assert [(row["lower"], row["upper"]) for row in table] == [
        (0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0),
    ]
    assert [row["count"] for row in table] == [2, 0, 0, 0, 1]
    assert table[0]["average_probability"] == pytest.approx(0.125)
    assert (table[0]["yes"], table[0]["actual_yes_frequency"]) == (1, 0.5)
    for row in table[1:4]:
        assert (row["yes"], row["average_probability"], row["actual_yes_frequency"]) == (
            0, None, None,
        )
    assert not recwarn.list


@pytest.mark.parametrize(
    ("probability", "position"),
    [
        (0.0, 0), (0.19999, 0), (0.2, 1), (0.4, 2), (0.59999, 2), (0.6, 3), (0.8, 4), (1.0, 4),
    ],
)
def test_boundary_belongs_to_the_higher_bin_and_1_to_the_last(probability, position):
    table = ev.calibration_table(pd.Series([1]), np.array([probability]))
    assert [row["count"] for row in table].index(1) == position
    assert sum(row["count"] for row in table) == 1


# --- Feature importance ---


def test_importance_uses_the_names_and_order_inside_the_model():
    """Train on reordered columns: positions would now give the wrong names."""
    table = make_partition("train")
    columns = prep.PREDICTORS[::-1]
    model = xm.XGBClassifier(**xm.SHARED_SETTINGS, **xm.CANDIDATES[3])
    model.fit(table[columns], table["target"])
    rows = ev.feature_importance(model)

    trees = model.get_booster().trees_to_dataframe()
    used = trees[trees["Feature"] != "Leaf"].groupby("Feature")["Gain"]
    assert {row["feature"] for row in rows} == set(prep.PREDICTORS)
    for row in rows:
        if row["feature"] in used.groups:
            assert row["average_gain"] == pytest.approx(used.mean()[row["feature"]], rel=1e-4)
            assert row["splits"] == used.size()[row["feature"]]
        else:
            assert (row["average_gain"], row["splits"]) == (None, 0)
    gains = [row["average_gain"] or 0 for row in rows]
    assert gains == sorted(gains, reverse=True) and gains[0] > 0
    assert rows[-1]["splits"] == 0  # The indicators are constant here, so never used.


@pytest.mark.parametrize("names", [None, ["f0", "f1"]])
def test_model_with_unknown_feature_names_is_refused(names):
    table = make_partition("train")
    values = table[["last_price", "rolling_mean_3"]]
    data = values.to_numpy() if names is None else values.set_axis(names, axis="columns")
    model = xm.XGBClassifier(**xm.SHARED_SETTINGS, **xm.CANDIDATES[0]).fit(data, table["target"])
    with pytest.raises(bl.ModelError, match="other features than expected"):
        ev.feature_importance(model)


# --- Nothing is trained, and no other partition is used ---


def test_works_without_the_other_partitions(runs):
    """If the files are gone, nothing can have opened them, not even to check them."""
    (runs.dataset / "train.parquet").unlink()
    (runs.dataset / "test.parquet").unlink()
    assert (runs.evaluate() / "manifest.json").exists()


def test_nothing_is_trained_and_no_final_test_is_run(runs, monkeypatch):
    def forbidden(*arguments: Any, **options: Any) -> None:
        pytest.fail("this must not be used")

    monkeypatch.setattr(xm.XGBClassifier, "fit", forbidden)
    monkeypatch.setattr(bl.Pipeline, "fit", forbidden)
    monkeypatch.setattr(bl.LogisticRegression, "fit", forbidden)
    for module, name in (
        (bl, "train_model"), (bl, "run_baseline"), (xm, "train_candidate"),
        (xm, "run_selection"), (xm, "run_final_test"), (xm, "_claim_final_test"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    runs.evaluate()
    assert not xm.FINAL_TEST_RECORDS.exists()


def test_only_validation_is_parsed_and_test_results_are_not(runs, monkeypatch):
    parsed = []
    read_parquet, read_text = pd.read_parquet, Path.read_text
    monkeypatch.setattr(
        pd, "read_parquet", lambda path: parsed.append(Path(path).name) or read_parquet(path)
    )
    monkeypatch.setattr(
        Path, "read_text", lambda p, *a, **k: parsed.append(p.name) or read_text(p, *a, **k)
    )
    assert (runs.logistic / "test_metrics.json").exists()
    run_dir = runs.evaluate()
    assert [name for name in parsed if name.endswith(".parquet")] == ["validation.parquet"]
    assert "test_metrics.json" not in parsed
    inputs = read(run_dir, "manifest.json")["provenance"]["inputs"]
    assert not {Path(name).name for name in inputs} & {
        "train.parquet", "test.parquet", "test_metrics.json",
    }


def test_saved_models_are_not_changed(runs):
    folders = (runs.dataset, runs.logistic, runs.xgboost)
    before = {path: path.read_bytes() for folder in folders for path in folder.iterdir()}
    runs.evaluate()
    assert {path: path.read_bytes() for folder in folders for path in folder.iterdir()} == before


# --- Checking the runs ---


def test_the_agreed_runs_are_fixed():
    assert ev.DATASET_RUN == "20261225T212308_097985Z"
    assert ev.LOGISTIC_RUN == "20261225T215024_780040Z"
    assert ev.XGBOOST_RUN == "20261226T171911_146397Z"
    folders = ev.run_evaluation.__defaults__
    assert [folder.name for folder in folders[:3]] == [
        ev.DATASET_RUN, ev.LOGISTIC_RUN, ev.XGBOOST_RUN,
    ]
    assert ev.THRESHOLD == 0.5


@pytest.mark.parametrize("which", ["dataset", "logistic", "xgboost"])
def test_folder_with_another_run_inside_is_refused(runs, which):
    change_manifest(getattr(runs, which), lambda m: m.update(run_id="other"))
    with pytest.raises(bl.ModelError, match="contains (dataset )?run other"):
        runs.evaluate()
    assert not runs.out.exists()


@pytest.mark.parametrize("which", ["logistic", "xgboost"])
def test_model_from_another_dataset_is_refused(runs, which):
    change_manifest(getattr(runs, which), lambda m: m.update(dataset_run="d0"))
    with pytest.raises(bl.ModelError, match="used dataset d0, not d1"):
        runs.evaluate()


def test_model_that_used_another_validation_file_is_refused(runs):
    def change(manifest: dict[str, Any]) -> None:
        inputs = manifest["provenance"]["inputs"]
        (name,) = [name for name in inputs if name.endswith("validation.parquet")]
        inputs[name] = "0" * 64

    change_manifest(runs.logistic, change)
    with pytest.raises(bl.ModelError, match="used another validation.parquet"):
        runs.evaluate()


def test_xgboost_compared_with_another_baseline_is_refused(runs):
    change_manifest(runs.xgboost, lambda m: m.update(baseline_run="b0"))
    with pytest.raises(bl.ModelError, match="compared with baseline b0"):
        runs.evaluate()


def test_changed_validation_file_is_refused(runs):
    table = runs.project.tables["validation"]
    table.assign(target=1 - table["target"]).to_parquet(runs.dataset / "validation.parquet")
    with pytest.raises(bl.ModelError, match="validation.parquet was changed"):
        runs.evaluate()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"complete": False}, "incomplete or failed"),
        ({"error": "failed"}, "incomplete or failed"),
        ({"predictors": ["last_price"]}, "other predictors"),
    ],
)
def test_unsuitable_dataset_is_refused(runs, changes, message):
    change_manifest(runs.dataset, lambda m: m.update(changes))
    with pytest.raises(bl.ModelError, match=message):
        runs.evaluate()


@pytest.mark.parametrize(
    ("which", "file"), [("logistic", "model.joblib"), ("xgboost", "model.json")]
)
def test_changed_model_is_refused(runs, which, file):
    (getattr(runs, which) / file).write_bytes(b"something else")
    with pytest.raises(ValueError, match=f"changed after it was saved.*{file}"):
        runs.evaluate()


def test_results_that_differ_from_day_8_are_refused():
    metrics = {"accuracy": 0.9, "brier_score": 0.1, "log_loss": 0.3, "roc_auc": None}
    ev.check_repeats({"xgboost": {"metrics": metrics}}, {"metrics": {"xgboost": metrics}})
    with pytest.raises(bl.ModelError, match="xgboost does not repeat"):
        ev.check_repeats(
            {"xgboost": {"metrics": metrics}},
            {"metrics": {"xgboost": metrics | {"log_loss": 0.300001}}},
        )


def test_run_stops_if_the_day_8_results_are_not_repeated(runs):
    path = runs.xgboost / "validation_metrics.json"
    report = read(runs.xgboost, path.name)
    report["metrics"]["logistic_regression"]["brier_score"] += 1e-6
    path.write_text(json.dumps(report))
    change_manifest(
        runs.xgboost,
        lambda m: m["provenance"]["outputs"].update({path.name: provenance.fingerprint(path)}),
    )
    with pytest.raises(bl.ModelError, match="logistic_regression does not repeat"):
        runs.evaluate()
    assert not runs.out.exists()


# --- The report ---


def test_report_describes_the_same_rows_for_every_approach(runs):
    run_dir = runs.evaluate()
    report = read(run_dir, "validation_diagnostics.json")
    table = runs.project.tables["validation"]
    yes = int(table["target"].sum())
    assert report["partition"] == "validation"
    assert report["warning"].startswith("VALIDATION RESULTS")
    assert (report["rows"], report["events"], report["threshold"]) == (40, 10, 0.5)
    assert report["class_distribution"] == {"no": 40 - yes, "yes": yes}
    assert [report[f"{name}_run"] for name in ("dataset", "logistic_regression", "xgboost")] == [
        "d1", runs.logistic.name, runs.xgboost.name,
    ]
    probabilities = {
        "xgboost": bl.predict_yes(xm.load_model(runs.xgboost), table),
        "logistic_regression": bl.predict_yes(bl.load_model(runs.logistic), table),
        "market_price": table["last_price"].to_numpy(),
    }
    assert report["approaches"] == {
        name: ev.diagnose(table["target"], values) for name, values in probabilities.items()
    }
    for result in report["approaches"].values():
        matrix = result["confusion_matrix"]
        assert matrix["tp"] + matrix["fn"] == yes
        assert (matrix["tp"] + matrix["tn"]) / 40 == pytest.approx(result["metrics"]["accuracy"])
        assert matrix["tp"] + matrix["fp"] == result["probabilities"]["at_or_above_threshold"]
        assert sum(row["count"] for row in result["calibration"]) == 40


def test_each_run_has_its_own_folder_and_provenance(runs):
    first = runs.evaluate()
    before = {path: path.read_bytes() for path in first.iterdir()}
    second = runs.evaluate()
    assert first != second
    assert {path: path.read_bytes() for path in first.iterdir()} == before
    manifest = read(second, "manifest.json")
    assert set(manifest["provenance"]["outputs"]) == {"validation_diagnostics.json"}
    assert "evaluate_validation.py" in {Path(n).name for n in manifest["provenance"]["inputs"]}
    assert provenance.rebuild_problems(manifest) == []


@pytest.mark.parametrize(("changes", "matches"), [("", True), ("?? it.py", False)])
def test_uncommitted_script_never_counts_as_matching(monkeypatch, changes, matches):
    def git(root: Path, *arguments: str) -> str:
        return changes if arguments[-1].endswith("evaluate_validation.py") else ""

    monkeypatch.setattr(provenance, "_git", git)
    recorded = {
        "inputs": {}, "environment": {}, "git": {"commit": "abc", "code_matches_commit": True},
    }
    ev._record_this_script(recorded)
    assert recorded["git"]["code_matches_commit"] is matches


def test_command_prints_a_comparison_with_the_warning(runs, monkeypatch, capsys):
    run_dir = runs.evaluate()
    monkeypatch.setattr(ev, "run_evaluation", lambda: run_dir)
    assert ev.main() == 0
    printed = capsys.readouterr().out
    for text in ("VALIDATION RESULTS", "logistic_regression", "precision", "rolling_mean_3"):
        assert text in printed


def test_undefined_values_are_printed_as_such(runs, capsys):
    report = json.loads((runs.evaluate() / "validation_diagnostics.json").read_text())
    report["approaches"]["xgboost"]["precision"] = None
    ev.print_report(report)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("precision"))
    assert line.split()[1] == "n/a"


def test_command_reports_a_failure_clearly(monkeypatch, capsys):
    def fail() -> None:
        raise bl.ModelError("the reason")

    monkeypatch.setattr(ev, "run_evaluation", fail)
    assert ev.main() == 1
    assert "Evaluation failed: the reason" in capsys.readouterr().out
