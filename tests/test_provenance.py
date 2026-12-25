"""Tests for provenance, and that no stage can overwrite an earlier run."""

import json
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

from app import provenance
from app.data import collect_markets as cm
from app.data import collect_price_history as ph
from app.data import preprocess as pp
from app.features import build_features as bf
from tests import test_build_features as features_tests
from tests import test_collect_price_history as history_tests
from tests import test_preprocess as preprocess_tests

api = history_tests.api  # The fake price API.


# --- Git and code ---


def git(folder: Path, *arguments: str) -> str:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    command = ["git", "-C", str(folder), *identity, *arguments]
    return subprocess.run(command, capture_output=True, text=True, check=True).stdout.strip()


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A small project with pipeline code, outside any repository."""
    root = tmp_path / "project"
    for name in ("app/data/a.py", "app/features/b.py", "app/provenance.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_bytes(b"x = 1\ny = 2\n")
    return root


needs_git = pytest.mark.skipif(shutil.which("git") is None, reason="Git is not installed")


@needs_git
def test_commit_is_recorded_with_whether_the_code_matches_it(project):
    git(project, "init")
    git(project, "add", ".")
    git(project, "commit", "-m", "first")
    commit = git(project, "rev-parse", "HEAD")

    (project / "notes.md").write_text("Not pipeline code.")
    state = provenance.git_state(project)
    assert (state["commit"], state["commit_status"]) == (commit, "available")
    assert state["code_matches_commit"] is True

    (project / "app" / "data" / "new.py").write_text("z = 3")
    state = provenance.git_state(project)
    assert state["commit"] == commit
    assert state["code_matches_commit"] is False


def assert_unavailable(state: dict[str, Any]) -> None:
    assert state["commit"] is None
    assert state["commit_status"] == "unavailable"
    assert state["unavailable_reason"]
    assert state["code_matches_commit"] is None


@needs_git
def test_repository_without_a_commit_is_reported(project):
    git(project, "init")
    assert_unavailable(provenance.git_state(project))


@needs_git
def test_commit_of_a_surrounding_repository_is_not_used(project):
    git(project.parent, "init")
    git(project.parent, "commit", "--allow-empty", "-m", "unrelated")
    assert_unavailable(provenance.git_state(project))


@pytest.mark.parametrize(
    "error",
    [
        FileNotFoundError("git is not installed"),
        subprocess.TimeoutExpired("git", 30),
        subprocess.CalledProcessError(128, "git", stderr="fatal: not a git repository"),
    ],
)
def test_run_continues_and_says_so_when_git_is_unavailable(monkeypatch, error):
    def fail(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(provenance.subprocess, "run", fail)
    recorded = provenance.start_provenance({"a": 1}, random_seed=5)
    assert_unavailable(recorded["git"])
    assert recorded["pipeline_version"] == provenance.PIPELINE_VERSION
    assert len(recorded["code_sha256"]) == 64
    assert (recorded["configuration"], recorded["random_seed"]) == ({"a": 1}, 5)


def test_code_fingerprint_ignores_line_endings_but_not_changes(project):
    before = provenance.code_fingerprint(project)
    file = project / "app" / "features" / "b.py"
    file.write_bytes(b"x = 1\r\ny = 2\r\n")
    assert provenance.code_fingerprint(project) == before
    file.write_bytes(b"x = 1\ny = 3\n")
    assert provenance.code_fingerprint(project) != before


def test_folder_fingerprint_notices_changed_renamed_and_new_files(tmp_path):
    (tmp_path / "a.json").write_text("1")
    seen = {provenance.fingerprint(tmp_path)}
    (tmp_path / "a.json").write_text("2")
    seen.add(provenance.fingerprint(tmp_path))
    (tmp_path / "a.json").rename(tmp_path / "b.json")
    seen.add(provenance.fingerprint(tmp_path))
    (tmp_path / "empty.json").touch()
    seen.add(provenance.fingerprint(tmp_path))
    assert len(seen) == 4


# --- Checking an old run ---


@pytest.fixture
def feature_run(tmp_path: Path) -> Path:
    features_tests.write_run(tmp_path / "prices", "run1", features_tests.make_prices())
    return bf.build_from_run("run1", tmp_path / "prices", tmp_path / "features").parent


def problems(run_dir: Path) -> list[str]:
    return provenance.rebuild_problems(json.loads((run_dir / "manifest.json").read_text()))


def test_run_with_everything_preserved_has_no_problems(feature_run):
    assert problems(feature_run) == []


def test_run_without_its_inputs_is_not_rebuildable(feature_run, tmp_path, monkeypatch, capsys):
    (tmp_path / "prices" / "run1" / "prices.parquet").unlink()
    (problem,) = problems(feature_run)
    assert problem.startswith("input was not preserved") and "prices.parquet" in problem

    monkeypatch.setattr("sys.argv", ["provenance", str(feature_run)])
    assert provenance.main() == 1
    printed = capsys.readouterr().out
    assert "Outputs: unchanged" in printed
    assert "Cannot be rebuilt" in printed


def test_changed_input_is_a_problem(feature_run, tmp_path):
    features_tests.make_prices(price=0.5).to_parquet(tmp_path / "prices/run1/prices.parquet")
    (problem,) = problems(feature_run)
    assert problem.startswith("input has changed")


@pytest.mark.parametrize(
    ("matches", "message"), [(True, "go back to commit abc"), (False, "was not committed")]
)
def test_changed_code_is_a_problem(feature_run, matches, message):
    manifest = json.loads((feature_run / "manifest.json").read_text())
    manifest["provenance"]["code_sha256"] = "other"
    manifest["provenance"]["git"] = {"commit": "abc", "code_matches_commit": matches}
    (problem,) = provenance.rebuild_problems(manifest)
    assert message in problem


def test_other_package_version_is_a_problem(feature_run):
    manifest = json.loads((feature_run / "manifest.json").read_text())
    manifest["provenance"]["environment"]["pandas"] = "1.0"
    assert provenance.rebuild_problems(manifest) == ["different versions of: pandas"]


def test_run_from_before_provenance_is_never_called_rebuildable(tmp_path, monkeypatch, capsys):
    (problem,) = provenance.rebuild_problems({"complete": True})
    assert "recorded no provenance" in problem
    (tmp_path / "manifest.json").write_text('{"complete": true}')
    monkeypatch.setattr("sys.argv", ["provenance", str(tmp_path)])
    assert provenance.main() == 1
    assert "Outputs: unknown" in capsys.readouterr().out


def test_downloaded_run_without_inputs_is_not_called_rebuildable():
    recorded = provenance.start_provenance({}, random_seed=None)
    assert provenance.rebuild_problems({"provenance": recorded}) == ["the run recorded no inputs"]


def test_run_changed_after_it_was_saved_is_refused(feature_run):
    pd.DataFrame({"market_id": ["1"]}).to_parquet(feature_run / "features.parquet")
    with pytest.raises(ValueError, match="changed after it was saved.*features.parquet"):
        provenance.open_run(feature_run.parent)


def test_interrupted_run_without_a_manifest_is_never_the_latest(feature_run):
    (feature_run.parent / "99990101T000000_000000Z").mkdir()
    assert provenance.open_run(feature_run.parent)[0] == feature_run


def test_no_run_at_all_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="no run with a manifest"):
        provenance.open_run(tmp_path)


# --- Earlier runs are never overwritten ---

Stage = Callable[[], Any]


@pytest.fixture(params=["collect_markets", "preprocess", "price_history", "rebuild", "features"])
def stage(request, tmp_path, monkeypatch, api) -> tuple[Any, Stage, Path]:
    """Return a stage's module, a function that runs it, and its output folder."""
    if request.param == "collect_markets":
        content = json.dumps({"markets": [preprocess_tests.make_market()]}).encode()
        monkeypatch.setattr(cm, "fetch_page", lambda *args: (content, json.loads(content)))
        return cm, lambda: cm.collect_markets(
            raw_dir=tmp_path / "raw", processed_dir=tmp_path / "out"
        ), tmp_path
    if request.param == "preprocess":
        preprocess_tests.write_run(tmp_path / "raw", "run1", [preprocess_tests.make_market()])
        return pp, lambda: pp.preprocess(tmp_path / "raw", tmp_path / "out"), tmp_path / "out"
    if request.param == "features":
        features_tests.write_run(tmp_path / "prices", "run1", features_tests.make_prices())
        return bf, lambda: bf.build_from_run(
            "run1", tmp_path / "prices", tmp_path / "out"
        ), tmp_path / "out"
    api.histories["101"] = [[history_tests.point(history_tests.T2, 0.45)]]
    options = {}
    if request.param == "rebuild":
        first = history_tests.collect(tmp_path, history_tests.make_market())
        options["rebuild"] = first["run_id"]
    return ph, lambda: history_tests.collect(
        tmp_path, history_tests.make_market(), **options
    ), tmp_path / "processed"


def snapshot(folder: Path) -> dict[Path, tuple[bytes, int]]:
    files = (path for path in folder.rglob("*") if path.is_file())
    return {
        path: (path.read_bytes(), path.stat().st_mtime_ns)
        for path in files if path.name != "input.parquet"  # The tests write this one.
    }


def test_second_run_gets_a_new_folder_and_leaves_the_first_unchanged(stage):
    _, run, folder = stage
    run()
    before = snapshot(folder)
    assert before
    run()
    after = snapshot(folder)
    assert {path: after[path] for path in before} == before
    assert len(after) > len(before)


def test_run_with_an_id_that_exists_is_refused_and_changes_nothing(stage, monkeypatch):
    module, run, folder = stage
    monkeypatch.setattr(module, "new_run_id", lambda *args: "20990101T000000_000000Z")
    run()
    before = snapshot(folder)
    with pytest.raises(FileExistsError):
        run()
    assert snapshot(folder) == before
