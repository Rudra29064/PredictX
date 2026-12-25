"""Record what produced each processed run, and check later whether it still holds.

Every stage writes to a new folder, <stage>/<run_id>/. Its manifest.json is written
last, so a folder without one was interrupted and is never used. The manifest's
"provenance" entry holds the code, settings, inputs and outputs of the run.

A fingerprint (SHA-256) proves whether a file has changed. It cannot bring the file
back: a dataset can be rebuilt only while its inputs still exist.

To check a run, from the project root:

    .\\.venv\\Scripts\\python.exe -m app.provenance data/processed/features/<run_id>
"""

import argparse
import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Raise this by hand whenever a code change can alter the processed data.
PIPELINE_VERSION = "1.1.0"

CODE_PATHS = ["app/provenance.py", "app/data", "app/features"]
PACKAGES = ["numpy", "pandas", "pyarrow"]  # These can affect the saved files.


# --- Run folders ------------------------------------------------------------


def new_run_id(moment: datetime | None = None) -> str:
    """Return an ID made from the UTC time, so that IDs sort from old to new."""
    return (moment or datetime.now(timezone.utc)).strftime("%Y%m%dT%H%M%S_%fZ")


def create_run_dir(parent: Path, run_id: str) -> Path:
    """Create the folder of a new run. Fails rather than reuse an existing one."""
    run_dir = parent / run_id
    run_dir.mkdir(parents=True)
    return run_dir


def open_run(parent: Path, run_id: str | None = None) -> tuple[Path, dict[str, Any]]:
    """Return the folder and manifest of a run, by default the latest.

    Refuses a run that did not finish, or whose files changed after it was saved.
    """
    if run_id is None:
        runs = sorted(path.parent.name for path in parent.glob("*/manifest.json"))
        if not runs:
            raise FileNotFoundError(f"no run with a manifest in {parent}; run the step before this")
        run_id = runs[-1]
    run_dir = parent / run_id
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("complete") is not True or manifest.get("error") is not None:
        raise ValueError(f"run {run_id} is incomplete or failed, so it cannot be used")
    changed = changed_outputs(run_dir, manifest)
    if changed:
        raise ValueError(f"run {run_id} was changed after it was saved: {changed}")
    return run_dir, manifest


# --- Recording --------------------------------------------------------------


def fingerprint(path: Path) -> str:
    """Return the SHA-256 of a file, or of all file names and contents in a folder."""
    if path.is_file():
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    if not path.is_dir():
        raise FileNotFoundError(f"cannot fingerprint {path}: it does not exist")
    files = {item.relative_to(path).as_posix(): item for item in path.rglob("*") if item.is_file()}
    lines = [f"{name} {fingerprint(files[name])}\n" for name in sorted(files)]
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def fingerprint_inputs(paths: list[Path]) -> dict[str, str]:
    """Return fingerprints by path, relative to the project where possible."""
    result = {}
    for path in paths:
        path = path.resolve()
        inside = path.is_relative_to(PROJECT_ROOT)
        name = path.relative_to(PROJECT_ROOT).as_posix() if inside else str(path)
        result[name] = fingerprint(path)
    return result


def code_fingerprint(root: Path = PROJECT_ROOT) -> str:
    """Return the SHA-256 of the pipeline code. Unlike a commit, it is always exact."""
    digest = hashlib.sha256()
    for name in CODE_PATHS:
        path = root / name
        for file in sorted(path.rglob("*.py")) if path.is_dir() else [path]:
            # Git may switch line endings between LF and CRLF, which changes nothing.
            content = file.read_bytes().replace(b"\r\n", b"\n")
            digest.update(f"{file.relative_to(root).as_posix()} {len(content)}\n".encode())
            digest.update(content)
    return digest.hexdigest()


def _git(root: Path, *arguments: str) -> str:
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(root), *arguments],
        capture_output=True, encoding="utf-8", errors="replace", timeout=30, check=True,
    )
    return result.stdout.strip()


def git_state(root: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Return the current commit, and whether the pipeline code differs from it.

    If there is no commit to report, commit is None and the reason is given.
    """
    try:
        if not Path(_git(root, "rev-parse", "--show-toplevel")).samefile(root):
            raise ValueError("the project folder is not the root of a Git repository")
        commit = _git(root, "rev-parse", "--verify", "HEAD")
        changes = _git(root, "status", "--porcelain", "--", *CODE_PATHS)
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        details = (getattr(error, "stderr", None) or str(error)).strip()
        return {
            "commit": None,
            "commit_status": "unavailable",
            "unavailable_reason": details,
            "code_matches_commit": None,
        }
    return {
        "commit": commit,
        "commit_status": "available",
        "unavailable_reason": None,
        "code_matches_commit": not changes,
    }


def _environment() -> dict[str, str]:
    versions = {name: metadata.version(name) for name in PACKAGES}
    return {"python": platform.python_version(), **versions}


def start_provenance(configuration: dict[str, Any], random_seed: int | None) -> dict[str, Any]:
    """Describe the code and settings of a run. The caller adds inputs and outputs.

    random_seed is None for a stage that uses no randomness.
    """
    return {
        "pipeline_version": PIPELINE_VERSION,
        "git": git_state(),
        "code_sha256": code_fingerprint(),
        "environment": _environment(),
        "configuration": configuration,
        "random_seed": random_seed,
        "inputs": {},
        "outputs": {},
    }


# --- Checking ---------------------------------------------------------------


def changed_outputs(run_dir: Path, manifest: dict[str, Any]) -> list[str]:
    """Return the outputs that are missing or no longer match their fingerprint.

    Runs from before provenance was recorded have nothing to compare.
    """
    outputs = manifest.get("provenance", {}).get("outputs", {})
    return [
        name for name, expected in outputs.items()
        if not (run_dir / name).exists() or fingerprint(run_dir / name) != expected
    ]


def rebuild_problems(manifest: dict[str, Any]) -> list[str]:
    """Return every known reason why a run cannot be rebuilt here and now.

    This looks at the run's direct inputs only, not at what those were made from.
    """
    recorded = manifest.get("provenance")
    if not recorded:
        return ["the run recorded no provenance, so its inputs and code are unknown"]
    problems = []
    if not recorded["inputs"]:
        problems.append("the run recorded no inputs")
    for name, expected in recorded["inputs"].items():
        path = PROJECT_ROOT / name
        if not path.exists():
            problems.append(f"input was not preserved: {name}")
        elif fingerprint(path) != expected:
            problems.append(f"input has changed: {name}")
    if recorded["code_sha256"] != code_fingerprint():
        git = recorded["git"]
        if git["code_matches_commit"]:
            problems.append(f"the code has changed; go back to commit {git['commit']}")
        else:
            problems.append("the code has changed, and the run's own code was not committed")
    current = _environment()
    different = [name for name in current if recorded["environment"].get(name) != current[name]]
    if different:
        problems.append(f"different versions of: {', '.join(different)}")
    return problems


def main() -> int:
    parser = argparse.ArgumentParser(description="Check a run's files, inputs and code.")
    parser.add_argument("run_dir", type=Path, help="a folder that contains manifest.json")
    run_dir = parser.parse_args().run_dir
    try:
        manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
        changed = changed_outputs(run_dir, manifest)
        problems = rebuild_problems(manifest)
    except (OSError, ValueError) as error:
        print(f"Cannot check this run: {error}")
        return 1
    recorded = bool(manifest.get("provenance", {}).get("outputs"))
    print(f"Outputs: {f'CHANGED {changed}' if changed else 'unchanged' if recorded else 'unknown'}")
    if problems:
        print("Cannot be rebuilt as it was:")
        for problem in problems:
            print(f"  - {problem}")
    else:
        print("Its direct inputs, code and package versions are all present and unchanged.")
    return 1 if changed or problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
