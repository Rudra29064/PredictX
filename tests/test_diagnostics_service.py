"""Tests for reading saved diagnostics.

Most use made-up artifacts in a temporary folder. One reads the real files, which are not
in Git, and is skipped where they are missing. Test results are never opened.
"""

import copy
import hashlib
import json
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from app.api import diagnostics_service as service

RUNS = {"evaluation": service.EVALUATION, "logistic": service.LOGISTIC, "pytorch": service.PYTORCH}
BINS = [
    {"lower": 0.0, "upper": 0.5, "count": 3, "yes": 1, "average_probability": 0.2,
     "actual_yes_frequency": 0.25},
    {"lower": 0.5, "upper": 1.0, "count": 0, "yes": 0, "average_probability": None,
     "actual_yes_frequency": None},
]
APPROACH = {
    "metrics": {}, "confusion_matrix": {"tn": 2, "fp": 0, "fn": 1, "tp": 0}, "precision": None,
    "recall": 0.0, "f1": 0.0, "calibration": BINS,
}
HISTORY = {
    "best_epoch": 1, "epochs": 2, "stopped_because": "patience",
    "training_log_loss": [0.7, 0.6], "validation_log_loss": [0.5, 0.6],
}
CONTENTS: dict[str, dict[str, Any]] = {
    "evaluation": {
        "validation_diagnostics.json": {
            "partition": "validation", "rows": 3, "events": 2, "threshold": 0.5,
            "logistic_regression_run": service.LOGISTIC.run_id,
            "xgboost_run": service.MODEL_RUNS["xgboost"][1],
            "class_distribution": {"no": 2, "yes": 1}, "split_warning": "Research split.",
            "warning": "slightly too good",
            "approaches": {
                name: APPROACH for name in ("xgboost", "logistic_regression", "market_price")
            },
            "xgboost_feature_importance": [
                {"feature": "last_price", "average_gain": 6.5, "splits": 4},
                {"feature": "price_points", "average_gain": None, "splits": 0},
            ],
        },
    },
    "logistic": {
        "model_config.json": {
            "features": ["price_points", "last_price"], "training_rows": 5,
            "coefficients": {"last_price": 0.8, "price_points": -0.3},
        },
    },
    "pytorch": {
        "model_config.json": {"hidden_layers": [4, 2]},
        "training_history.json": {
            "candidates": [
                {**HISTORY, "hidden_layers": [8], "best_epoch": 2},
                {**HISTORY, "hidden_layers": [4, 2]},
            ],
        },
    },
}


def write_run(folder: Path, key: str, contents: dict[str, Any], **manifest: Any) -> Path:
    """Save the files of one run with a manifest that fits them, and return its folder."""
    run = RUNS[key]
    run_dir = folder / run.folder / run.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    ids = {"run_id": run.run_id, "dataset_run": service.DATASET_RUN}
    outputs = {}
    for name, content in contents.items():
        (run_dir / name).write_text(json.dumps(ids | content))
        outputs[name] = hashlib.sha256((run_dir / name).read_bytes()).hexdigest()
    configuration = {"dataset_run": service.DATASET_RUN, **run.configuration}
    provenance = {"configuration": configuration, "outputs": outputs}
    saved = {**ids, "complete": True, "error": None, **run.manifest, "provenance": provenance}
    (run_dir / "manifest.json").write_text(json.dumps(saved | manifest))
    return run_dir


def write_artifacts(folder: Path) -> None:
    for key, contents in CONTENTS.items():
        write_run(folder, key, contents)


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    write_artifacts(tmp_path)
    monkeypatch.setattr(service, "ARTIFACTS_DIR", tmp_path)
    return tmp_path


def refuse(caplog: pytest.LogCaptureFixture, reason: str) -> None:
    """Check that nothing is returned, for this reason, and that clients are not told it."""
    caplog.clear()
    with pytest.raises(service.DiagnosticsDataError) as caught:
        service.get_diagnostics()
    assert str(caught.value) == service.UNUSABLE
    assert reason in caplog.text


# --- A correct answer ---


def test_saved_values_are_returned_unchanged(folder):
    result = service.get_diagnostics().model_dump()
    assert result["partition"] == "validation"
    assert result["dataset_run"] == service.DATASET_RUN
    assert (result["training_markets"], result["validation_markets"]) == (5, 3)
    assert (result["validation_events"], result["threshold"]) == (2, 0.5)
    assert result["class_distribution"] == {"no": 2, "yes": 1}
    assert result["split_warning"] == "Research split."
    saved = {key: APPROACH[key] for key in service.SAVED_FOR_EACH}
    approaches = {each.pop("name"): each for each in result["approaches"]}
    assert list(approaches) == ["logistic_regression", "xgboost", "pytorch", "market_price"]
    for name in ("logistic_regression", "xgboost", "market_price"):
        assert approaches[name] == {**saved, "unavailable": []}
    assert result["xgboost_importance"] == (
        CONTENTS["evaluation"]["validation_diagnostics.json"]["xgboost_feature_importance"]
    )
    assert result["logistic_coefficients"] == [
        {"feature": "price_points", "coefficient": -0.3},
        {"feature": "last_price", "coefficient": 0.8},
    ]


def test_missing_pytorch_diagnostics_are_named_and_not_invented(folder):
    approaches = {each.name: each for each in service.get_diagnostics().approaches}
    assert approaches["pytorch"].model_dump() == {
        "name": "pytorch", "confusion_matrix": None, "precision": None, "recall": None,
        "f1": None, "calibration": None,
        "unavailable": [
            "confusion_matrix", "precision", "recall", "f1", "calibration", "feature_importance",
        ],
    }
    # Undefined, because it never answered YES. That is a result, and not a gap.
    assert approaches["xgboost"].precision is None
    assert approaches["xgboost"].unavailable == []


def test_history_is_the_one_of_the_selected_network(folder):
    assert service.get_diagnostics().pytorch_training.model_dump() == {
        "hidden_layers": [4, 2], "best_epoch": 1, "epochs": 2,
        "training_log_loss": [0.7, 0.6], "validation_log_loss": [0.5, 0.6],
    }


def test_caveats_give_the_sample_and_do_not_claim_a_known_bias(folder):
    text = " ".join(service.get_diagnostics().caveats)
    assert "learned from 5 markets of an older dataset, not from all markets" in text
    assert "only the 3 validation markets" in text
    assert "not final test results" in text
    assert "may be optimistically biased, by an unknown amount" in text
    assert "slightly" not in text


# --- Files that cannot be trusted ---


@pytest.mark.parametrize(
    ("key", "name"), [(key, name) for key, run in RUNS.items() for name in run.files]
)
def test_missing_changed_or_malformed_file_is_refused(folder, caplog, key, name):
    path = folder / RUNS[key].folder / RUNS[key].run_id / name
    original = path.read_bytes()
    path.write_bytes(original + b" ")  # Still valid JSON with the same values.
    refuse(caplog, f"{name} of {RUNS[key].folder} was changed")
    path.unlink()
    refuse(caplog, "FileNotFoundError")

    path.write_bytes(b"{not json")
    manifest = json.loads(path.with_name("manifest.json").read_text())
    manifest["provenance"]["outputs"][name] = hashlib.sha256(b"{not json").hexdigest()
    path.with_name("manifest.json").write_text(json.dumps(manifest))
    refuse(caplog, "JSONDecodeError")


@pytest.mark.parametrize("key", RUNS)
@pytest.mark.parametrize("content", [None, b"{not json", b"[]", b"{}"])
def test_missing_or_malformed_manifest_is_refused(folder, caplog, key, content):
    path = folder / RUNS[key].folder / RUNS[key].run_id / "manifest.json"
    path.unlink() if content is None else path.write_bytes(content)
    refuse(caplog, "Diagnostics are unavailable")


@pytest.mark.parametrize("key", RUNS)
@pytest.mark.parametrize(
    "change",
    [{"complete": False}, {"error": "failed"}, {"run_id": "other"}, {"dataset_run": "other"}],
)
def test_manifest_of_a_failed_or_other_run_is_refused(folder, caplog, key, change):
    write_run(folder, key, CONTENTS[key], **change)
    refuse(caplog, f"manifest of {RUNS[key].folder}: {next(iter(change))}")


@pytest.mark.parametrize(
    ("key", "name"), [(key, name) for key, run in RUNS.items() for name in run.configuration]
)
@pytest.mark.parametrize("value", ["test", ["validation", "test"]])
def test_other_recorded_partitions_are_refused(folder, caplog, key, name, value):
    run_dir = write_run(folder, key, CONTENTS[key])
    manifest = json.loads((run_dir / "manifest.json").read_text())
    manifest["provenance"]["configuration"][name] = value
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    refuse(caplog, f"manifest of {RUNS[key].folder}: {name}")


def test_manifest_that_reports_other_partitions_is_refused(folder, caplog):
    write_run(folder, "evaluation", CONTENTS["evaluation"], partition="test")
    refuse(caplog, "manifest of evaluation: partition")
    write_run(folder, "evaluation", CONTENTS["evaluation"])
    write_run(folder, "pytorch", CONTENTS["pytorch"], test_set_used=True)
    refuse(caplog, "manifest of pytorch: test_set_used")


def damage(change: Callable[[dict[str, Any]], Any]) -> dict[str, Any]:
    """Return changed evaluation files. write_run() gives them a valid fingerprint."""
    contents = copy.deepcopy(CONTENTS["evaluation"])
    change(contents["validation_diagnostics.json"])
    return contents


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (lambda d: d.update(partition="test"), "partition is 'test'"),
        (lambda d: d.pop("partition"), "partition is None"),
        (lambda d: d.update(run_id="other"), "run_id is 'other'"),
        (lambda d: d.update(dataset_run="other"), "dataset_run is 'other'"),
        (lambda d: d.update(xgboost_run="other"), "xgboost_run is 'other'"),
        (lambda d: d.update(logistic_regression_run="x"), "logistic_regression_run is 'x'"),
        (lambda d: d["approaches"].pop("market_price"), "KeyError"),
        (lambda d: d["approaches"]["xgboost"].pop("f1"), "KeyError"),
        (lambda d: d["approaches"]["xgboost"].update(recall=1.5), "ValidationError"),
        (lambda d: d["approaches"]["xgboost"].update(recall=float("nan")), "ValidationError"),
        (lambda d: d["approaches"]["xgboost"]["confusion_matrix"].update(tn=9), "do not cover"),
        (lambda d: d["approaches"]["xgboost"]["calibration"].pop(0), "do not cover"),
        (lambda d: d.update(rows=4), "do not cover all 4"),
        (lambda d: d.update(approaches=[]), "TypeError"),
    ],
)
def test_wrong_content_is_refused_even_with_a_valid_fingerprint(folder, caplog, change, reason):
    write_run(folder, "evaluation", damage(change))
    refuse(caplog, reason)


def test_history_without_the_selected_network_is_refused(folder, caplog):
    contents = CONTENTS["pytorch"] | {"model_config.json": {"hidden_layers": [99]}}
    write_run(folder, "pytorch", contents)
    refuse(caplog, "StopIteration")


# --- Test results stay closed ---

accessed: list[tuple[str, str]] | None = None


def _record(event: str, args: tuple[Any, ...]) -> None:
    if accessed is not None and event in ("open", "os.listdir", "os.scandir", "glob.glob"):
        accessed.append((event, str(args[0])))


sys.addaudithook(_record)  # Python calls it for every file that it opens. It stays installed.


def watch(folder: Path) -> list[tuple[str, str]]:
    """Return the artifact files and folders that Python accesses for one answer."""
    global accessed
    accessed = []
    try:
        service.get_diagnostics()
    finally:
        found, accessed = accessed, None
    return [
        (event, Path(name).relative_to(folder).as_posix())
        for event, name in found if Path(name).is_relative_to(folder)
    ]


EXPECTED_ACCESS = sorted(
    ("open", f"{run.folder}/{run.run_id}/{name}")
    for run in RUNS.values() for name in ("manifest.json", *run.files)
)


def test_only_the_listed_files_are_opened_and_no_folder_is_listed(folder):
    (folder / service.LOGISTIC.folder / service.LOGISTIC.run_id / "test_metrics.json").touch()
    assert sorted(watch(folder)) == EXPECTED_ACCESS
    assert not any("test" in name for _, name in EXPECTED_ACCESS)


def test_service_does_not_import_the_database():
    code = (
        "import sys, app.api.diagnostics_service; "
        "print({'sqlalchemy', 'app.api.database', 'torch'} & sys.modules.keys())"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=service.PROJECT_ROOT, capture_output=True, text=True,
        check=True,
    )
    assert result.stdout.strip() == "set()"


# --- The real files ---


def test_real_diagnostics_equal_the_saved_files():
    path = service.ARTIFACTS_DIR / "evaluation" / service.EVALUATION.run_id
    if not path.exists():
        pytest.skip("the saved diagnostics are not in Git")
    assert sorted(watch(service.ARTIFACTS_DIR)) == EXPECTED_ACCESS
    result = service.get_diagnostics()
    saved = json.loads((path / "validation_diagnostics.json").read_text(encoding="utf-8"))
    assert (result.training_markets, result.validation_markets) == (96, 113)
    assert result.validation_events == 12
    for approach in result.approaches:
        if approach.name != "pytorch":
            expected = saved["approaches"][approach.name]
            assert approach.model_dump(include=set(service.SAVED_FOR_EACH)) == {
                key: expected[key] for key in service.SAVED_FOR_EACH
            }
    assert len(result.logistic_coefficients) == len(result.xgboost_importance) == 9
    history = result.pytorch_training
    assert (history.hidden_layers, history.best_epoch, history.epochs) == ([64, 32], 127, 177)
    assert len(history.training_log_loss) == len(history.validation_log_loss) == 177
