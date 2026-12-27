"""Tests for the baseline model. All data here is made up; the real test set is not used."""

import json
import math
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.exceptions import ConvergenceWarning

from app import provenance
from app.features.build_features import LeakageError
from app.models import baseline as bl
from app.models import prepare_dataset as prep

DATES = {"train": "2025-05-25", "validation": "2025-05-27", "test": "2025-05-29"}


def make_partition(name: str, rows: int = 40) -> pd.DataFrame:
    """Random but repeatable markets, in which a higher price makes YES more likely."""
    seed = list(DATES).index(name)
    random = np.random.default_rng(seed)
    price = random.uniform(0.02, 0.98, rows)
    table = pd.DataFrame(
        {
            "market_id": [f"{name}-{n}" for n in range(rows)],
            "event_id": [f"event-{name}-{n // 4}" for n in range(rows)],
            "prediction_time": pd.Timestamp(f"{DATES[name]}T12:00", tz="UTC"),
            "last_price": price,
            "price_change_24h": random.normal(0, 0.05, rows),
            "rolling_mean_3": price * 0.98,
            "rolling_mean_7": price * 0.95,
            "rolling_std_3": random.uniform(0, 0.1, rows),
            "rolling_std_7": random.uniform(0, 0.1, rows),
            "price_points": random.integers(7, 60, rows),
            "price_change_24h_missing": 0,
            "rolling_mean_3_missing": 0,
            "rolling_mean_7_missing": 0,
            "rolling_std_3_missing": 0,
            "rolling_std_7_missing": 0,
            "target": (random.uniform(0, 1, rows) < price).astype("int64"),
        }
    )
    assert set(table["target"]) == {0, 1}
    return table[prep.DATASET_COLUMNS]


class Dataset:
    """A saved dataset run in a temporary folder, and a way to use it."""

    def __init__(self, folder: Path) -> None:
        self.datasets = folder / "datasets"
        self.out = folder / "baseline"
        self.tables = {name: make_partition(name) for name in DATES}

    def save(self, run_id: str = "d1", **changes: Any) -> Path:
        run = self.datasets / run_id
        run.mkdir(parents=True)
        for name, table in self.tables.items():
            table.to_parquet(run / f"{name}.parquet", index=False)
        manifest = {
            "rows_saved": {name: len(table) for name, table in self.tables.items()},
            "predictors": prep.PREDICTORS,
            "target": "target",
            "imputation_values": {
                "price_change_24h": 0.0,
                "rolling_mean_3": 0.2,
                "rolling_mean_7": 0.2,
                "rolling_std_3": 0.01,
                "rolling_std_7": 0.01,
            },
            "provenance": {
                "inputs": {},
                "outputs": {path.name: provenance.fingerprint(path) for path in run.iterdir()},
            },
            "complete": True,
            "error": None,
        }
        (run / "manifest.json").write_text(json.dumps(manifest | changes))
        return run

    def run(self, run_id: str | None = None, final_test: bool = True) -> Path:
        return bl.run_baseline(run_id, final_test, self.datasets, self.out)


@pytest.fixture
def dataset(tmp_path: Path) -> Dataset:
    return Dataset(tmp_path)


@pytest.fixture
def run_dir(dataset: Dataset) -> Path:
    dataset.save()
    return dataset.run()


def read(run_dir: Path, name: str) -> dict[str, Any]:
    def refuse(text: str) -> None:
        raise ValueError(f"{text} is not valid JSON")

    return json.loads((run_dir / name).read_text(encoding="utf-8"), parse_constant=refuse)


# --- Loading ---


def test_partition_is_loaded_unchanged(dataset):
    run = dataset.save()
    _, manifest = provenance.open_run(dataset.datasets)
    for name, table in dataset.tables.items():
        pd.testing.assert_frame_equal(bl.load_partition(run, manifest, name), table)


@pytest.mark.parametrize("column", ["last_price", "rolling_std_7_missing", "target", "event_id"])
def test_missing_column_is_refused(dataset, column):
    dataset.tables["train"] = dataset.tables["train"].drop(columns=column)
    dataset.save()
    with pytest.raises(LeakageError, match=column):
        dataset.run()
    assert not dataset.out.exists()


@pytest.mark.parametrize("column", ["yes_won", "price_history_days"])
def test_extra_column_is_refused(dataset, column):
    dataset.tables["validation"][column] = 1
    dataset.save()
    with pytest.raises(LeakageError, match=column):
        dataset.run()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_missing_or_infinite_feature_is_refused(dataset, bad):
    dataset.tables["train"].loc[0, "rolling_mean_3"] = bad
    dataset.save()
    with pytest.raises(prep.DatasetError, match="missing or infinite"):
        dataset.run()


def test_other_targets_are_refused(dataset):
    dataset.tables["train"].loc[0, "target"] = 2
    dataset.save()
    with pytest.raises(bl.ModelError, match="train has targets other than 0 and 1"):
        dataset.run()


def test_duplicate_market_is_refused(dataset):
    dataset.tables["train"].loc[1, "market_id"] = "train-0"
    dataset.save()
    with pytest.raises(bl.ModelError, match="duplicate market IDs"):
        dataset.run()


def test_row_count_must_match_the_manifest(dataset):
    dataset.save(rows_saved={"train": 39, "validation": 40, "test": 40})
    with pytest.raises(bl.ModelError, match="train has 40 rows, but the manifest says 39"):
        dataset.run()


@pytest.mark.parametrize("changes", [{"predictors": ["last_price"]}, {"target": "other"}])
def test_dataset_made_for_other_code_is_refused(dataset, changes):
    dataset.save(**changes)
    with pytest.raises(bl.ModelError, match="other predictors than this code expects"):
        dataset.run()


@pytest.mark.parametrize("changes", [{"complete": False}, {"error": "failed"}])
def test_unfinished_dataset_is_refused(dataset, changes):
    dataset.save(**changes)
    with pytest.raises(ValueError, match="incomplete or failed"):
        dataset.run()


def test_changed_dataset_file_is_refused(dataset):
    run = dataset.save()
    dataset.tables["test"].iloc[1:].to_parquet(run / "test.parquet")
    with pytest.raises(ValueError, match="changed after it was saved.*test.parquet"):
        dataset.run()


@pytest.mark.parametrize("name", ["validation", "test"])
@pytest.mark.parametrize("key", ["market_id", "event_id"])
def test_market_or_event_shared_with_training_is_refused(dataset, name, key):
    dataset.tables[name].loc[0, key] = dataset.tables["train"].loc[0, key]
    dataset.save()
    with pytest.raises(bl.ModelError, match=f"{name} shares {key} values with training"):
        dataset.run()


@pytest.mark.parametrize("name", ["validation", "test"])
def test_partition_must_begin_after_training(dataset, name):
    dataset.tables[name]["prediction_time"] = pd.Timestamp("2025-05-25T12:00", tz="UTC")
    dataset.save()
    with pytest.raises(bl.ModelError, match=f"{name} does not begin after"):
        dataset.run()


# --- Training ---


def test_only_training_rows_reach_the_model(dataset, monkeypatch):
    seen = []
    train_model = bl.train_model
    monkeypatch.setattr(bl, "train_model", lambda table: seen.append(table) or train_model(table))
    dataset.save()
    dataset.run()
    (table,) = seen
    pd.testing.assert_frame_equal(table, dataset.tables["train"])


def test_scaler_uses_the_training_mean_and_deviation(run_dir, dataset):
    config = read(run_dir, "model_config.json")
    values = dataset.tables["train"][prep.PREDICTORS]
    assert config["training_mean"] == pytest.approx(values.mean().to_dict())
    for name in prep.BASE_FEATURES:
        assert config["training_scale"][name] == pytest.approx(values[name].std(ddof=0))


@pytest.mark.parametrize("name", ["validation", "test"])
def test_other_partitions_cannot_change_the_model(dataset, name):
    dataset.save("d1")
    dataset.tables[name]["last_price"] = 0.5
    dataset.tables[name]["target"] = 1 - dataset.tables[name]["target"]
    dataset.save("d2")
    first, second = (read(dataset.run(run), "model_config.json") for run in ("d1", "d2"))
    for key in ("training_mean", "training_scale", "coefficients", "intercept"):
        assert first[key] == second[key]


def test_other_partitions_are_read_only_after_training(dataset, monkeypatch):
    events = []
    load, train_model = bl.load_partition, bl.train_model
    monkeypatch.setattr(bl, "load_partition", lambda *a: events.append(a[2]) or load(*a))
    monkeypatch.setattr(bl, "train_model", lambda t: events.append("fit") or train_model(t))
    dataset.save()
    dataset.run()
    assert events == ["train", "fit", "validation", "test"]


def test_test_set_is_left_alone_unless_asked_for(dataset, monkeypatch):
    loaded = []
    load = bl.load_partition
    monkeypatch.setattr(bl, "load_partition", lambda *a: loaded.append(a[2]) or load(*a))
    dataset.save()
    run_dir = bl.run_baseline(None, datasets_dir=dataset.datasets, baseline_dir=dataset.out)
    assert loaded == ["train", "validation"]
    assert not (run_dir / "test_metrics.json").exists()
    manifest = read(run_dir, "manifest.json")
    assert manifest["test_set_used"] is False
    assert not any("test.parquet" in name for name in manifest["provenance"]["inputs"])


def test_training_needs_both_classes(dataset):
    dataset.tables["train"]["target"] = 0
    dataset.save()
    with pytest.raises(bl.ModelError, match="needs both YES and NO"):
        dataset.run()


def test_model_that_does_not_converge_is_refused(monkeypatch):
    def fit(self: Any, *args: Any) -> None:
        bl.warnings.warn("too few iterations", ConvergenceWarning)

    monkeypatch.setattr(bl.Pipeline, "fit", fit)
    with pytest.raises(bl.ModelError, match="did not converge: too few iterations"):
        bl.train_model(make_partition("train"))


def test_agreed_settings_are_used_and_recorded(run_dir):
    config = read(run_dir, "model_config.json")
    assert config["steps"] == ["StandardScaler", "LogisticRegression"]
    agreed = {"alpha": 1.0, "max_iter": 1000, "solver": "auto", "class_weight": None}
    assert config["classifier_parameters"].items() >= agreed.items()
    assert config["class_weight"] is None
    assert config["solver_used"] not in ("auto", None)
    assert config["features"] == prep.PREDICTORS
    assert config["threshold"] == 0.5
    assert config["training_rows"] == 40
    assert config["versions"].keys() >= {"python", "numpy", "pandas", "scikit-learn", "joblib"}


# --- Probabilities ---


def test_probabilities_have_the_right_shape_and_range():
    model = bl.train_model(make_partition("train"))
    table = make_partition("test")
    probability = bl.predict_yes(model, table)
    assert probability.shape == (len(table),)
    assert ((probability >= 0) & (probability <= 1)).all()
    # It is the probability of YES, so it follows the price in this data.
    assert np.corrcoef(probability, table["last_price"])[0, 1] > 0.5


def test_probabilities_match_the_formula(run_dir, dataset):
    """Calculate them by hand from the saved numbers: scale, add up, then sigmoid."""
    config = read(run_dir, "model_config.json")
    table = dataset.tables["test"]
    score = np.full(len(table), config["intercept"])
    for name in prep.PREDICTORS:
        scaled = (table[name] - config["training_mean"][name]) / config["training_scale"][name]
        score += config["coefficients"][name] * scaled.to_numpy()
    expected = 1 / (1 + np.exp(-score))
    assert bl.predict_yes(bl.load_model(run_dir), table) == pytest.approx(expected)


def test_prediction_needs_every_column():
    model = bl.train_model(make_partition("train"))
    with pytest.raises(bl.ModelError, match="missing.*rolling_mean_3"):
        bl.predict_yes(model, make_partition("test").drop(columns="rolling_mean_3"))


# --- Metrics ---


def test_metrics_match_a_calculation_by_hand():
    metrics = bl.calculate_metrics(pd.Series([1, 0, 1, 0]), [0.9, 0.2, 0.4, 0.6])
    assert metrics["accuracy"] == 0.5
    assert metrics["brier_score"] == pytest.approx((0.01 + 0.04 + 0.36 + 0.36) / 4)
    logs = math.log(0.9) + math.log(0.8) + math.log(0.4) + math.log(0.4)
    assert metrics["log_loss"] == pytest.approx(-logs / 4)
    assert metrics["roc_auc"] == 0.75  # 3 of the 4 YES/NO pairs are in the right order.


def test_probability_of_exactly_half_counts_as_yes():
    assert bl.calculate_metrics(pd.Series([1, 0]), [0.5, 0.4999])["accuracy"] == 1


@pytest.mark.parametrize("only", [0, 1])
def test_one_class_gives_no_roc_auc_but_other_metrics(only, recwarn):
    metrics = bl.calculate_metrics(pd.Series([only, only]), [0.3, 0.3])
    chance = 0.3 if only else 0.7
    assert metrics["roc_auc"] is None
    assert metrics["brier_score"] == pytest.approx((1 - chance) ** 2)
    assert metrics["log_loss"] == pytest.approx(-math.log(chance))
    assert not recwarn.list


def test_certain_and_wrong_price_gives_a_large_but_finite_log_loss():
    loss = bl.calculate_metrics(pd.Series([1, 0]), [0.0, 0.0])["log_loss"]
    assert math.isfinite(loss) and loss > 10


@pytest.mark.parametrize(
    ("target", "probability", "message"),
    [
        ([1, 0], [0.5], "do not fit"),
        ([], [], "do not fit"),
        ([1, 0], [0.5, 1.1], "from 0 to 1"),
        ([1, 0], [0.5, -0.1], "from 0 to 1"),
        ([1, 0], [0.5, float("nan")], "from 0 to 1"),
        ([1, 2], [0.5, 0.5], "must be 0 or 1"),
    ],
)
def test_invalid_scores_are_refused(target, probability, message):
    with pytest.raises(bl.ModelError, match=message):
        bl.calculate_metrics(pd.Series(target, dtype="int64"), probability)


@pytest.mark.parametrize("name", ["validation", "test"])
def test_market_baseline_is_the_price_itself(run_dir, dataset, name):
    report = read(run_dir, f"{name}_metrics.json")
    table = dataset.tables[name]
    price, target = table["last_price"], table["target"]
    market = report["metrics"]["market_price"]
    assert market["brier_score"] == pytest.approx(((price - target) ** 2).mean())
    assert market["accuracy"] == pytest.approx(((price >= 0.5) == (target == 1)).mean())
    model = bl.calculate_metrics(target, bl.predict_yes(bl.load_model(run_dir), table))
    assert report["metrics"]["logistic_regression"] == model


# --- Reporting ---


def scores(accuracy: float, brier: float, loss: float, auc: float | None) -> dict[str, Any]:
    return {"accuracy": accuracy, "brier_score": brier, "log_loss": loss, "roc_auc": auc}


def test_comparison_knows_which_direction_is_better():
    better = bl.compare(scores(0.9, 0.1, 0.3, 0.8), scores(0.8, 0.2, 0.2, 0.8))
    assert better == {
        "accuracy": "logistic_regression", "brier_score": "logistic_regression",
        "log_loss": "market_price", "roc_auc": "tie",
    }
    text = bl.conclude(better)
    assert "better than the market price on: accuracy, brier_score;" in text
    assert "worse on: log_loss;" in text
    assert "tied or undefined on: roc_auc." in text


def test_model_that_loses_is_never_said_to_win():
    better = bl.compare(scores(0.7, 0.3, 0.9, None), scores(0.8, 0.2, 0.2, None))
    assert better["roc_auc"] == "undefined"
    assert "better than the market price on: nothing;" in bl.conclude(better)


def test_validation_and_test_reports_are_separate_and_labelled(run_dir, dataset):
    validation, test = (read(run_dir, f"{name}_metrics.json") for name in ("validation", "test"))
    assert (validation["partition"], test["partition"]) == ("validation", "test")
    assert validation["role"].startswith("Validation results")
    assert test["role"].startswith("Final test results")
    assert validation["metrics"] != test["metrics"]
    for name, report in (("validation", validation), ("test", test)):
        yes = int(dataset.tables[name]["target"].sum())
        assert report["rows"] == 40
        assert report["class_distribution"] == {"no": 40 - yes, "yes": yes}
        assert report["always_no_accuracy"] == pytest.approx((40 - yes) / 40)
        assert report["dataset_run"] == "d1"
        assert report["run_id"] == run_dir.name
        assert "not a realistic live backtest" in report["split_warning"]


def test_one_class_in_the_test_set_is_saved_as_valid_json(dataset):
    dataset.tables["test"]["target"] = 0
    dataset.save()
    report = read(dataset.run(), "test_metrics.json")
    assert report["metrics"]["logistic_regression"]["roc_auc"] is None
    assert report["better"]["roc_auc"] == "undefined"
    assert report["roc_auc_undefined_because"] == "only one class is present"
    assert report["always_no_accuracy"] == 1


def test_nan_is_never_written(tmp_path):
    with pytest.raises(ValueError, match="JSON compliant"):
        bl._save_strict_json({"a": float("nan")}, tmp_path / "a.json")
    assert not (tmp_path / "a.json").exists()


# --- Saving, loading and provenance ---


def test_reloaded_model_gives_identical_probabilities(run_dir, dataset):
    fresh = bl.train_model(dataset.tables["train"])
    loaded = bl.load_model(run_dir)
    for table in dataset.tables.values():
        np.testing.assert_array_equal(bl.predict_yes(loaded, table), bl.predict_yes(fresh, table))


def test_changed_model_file_is_never_loaded(run_dir, monkeypatch):
    joblib.dump("something else", run_dir / "model.joblib")
    monkeypatch.setattr(bl.joblib, "load", lambda path: pytest.fail("it was loaded"))
    with pytest.raises(ValueError, match="changed after it was saved.*model.joblib"):
        bl.load_model(run_dir)


def change_manifest(run_dir: Path, change: Callable[[dict[str, Any]], Any]) -> None:
    manifest = read(run_dir, "manifest.json")
    change(manifest)
    (run_dir / "manifest.json").write_text(json.dumps(manifest))


def test_model_without_a_fingerprint_is_not_loaded(run_dir):
    change_manifest(run_dir, lambda m: m["provenance"]["outputs"].pop("model.joblib"))
    with pytest.raises(bl.ModelError, match="no fingerprint for its model"):
        bl.load_model(run_dir)


def test_model_from_another_scikit_learn_is_not_loaded(run_dir):
    change_manifest(
        run_dir, lambda m: m["provenance"]["environment"].update({"scikit-learn": "0.1"})
    )
    with pytest.raises(bl.ModelError, match="saved with scikit-learn 0.1"):
        bl.load_model(run_dir)


def test_manifest_records_the_dataset_code_and_outputs(run_dir, dataset):
    manifest = read(run_dir, "manifest.json")
    assert manifest["dataset_run"] == "d1"
    assert manifest["run_id"] == run_dir.name
    assert manifest["created_at"].startswith(f"{run_dir.name[:4]}-")
    assert manifest["test_set_used"] is True
    recorded = manifest["provenance"]
    assert set(recorded["outputs"]) == {path.name for path in run_dir.iterdir()} - {
        "manifest.json"
    }
    assert {Path(name).name for name in recorded["inputs"]} == {
        "train.parquet", "validation.parquet", "test.parquet", "manifest.json", "baseline.py",
        "prepare_dataset.py",
    }
    for name in dataset.tables:
        file = (dataset.datasets / "d1" / f"{name}.parquet").resolve()
        assert recorded["inputs"][str(file)] == provenance.fingerprint(file)
    assert recorded["environment"].keys() >= {"scikit-learn", "scipy", "joblib", "pandas"}
    assert recorded["git"].keys() >= {"commit", "commit_status"}
    assert provenance.rebuild_problems(manifest) == []


@pytest.mark.parametrize(("changes", "matches"), [("", True), ("?? app/models/baseline.py", False)])
def test_uncommitted_model_code_never_counts_as_matching(monkeypatch, changes, matches):
    monkeypatch.setattr(provenance, "_git", lambda *arguments: changes)
    recorded = {
        "inputs": {}, "environment": {}, "git": {"commit": "abc", "code_matches_commit": True},
    }
    bl._record_modules(recorded)
    assert recorded["git"]["model_code_matches_commit"] is matches
    assert recorded["git"]["code_matches_commit"] is matches


def test_second_run_repeats_the_results_and_leaves_the_first_alone(run_dir, dataset):
    before = {path: path.read_bytes() for path in run_dir.iterdir()}
    again = dataset.run()
    assert again != run_dir
    assert {path: path.read_bytes() for path in run_dir.iterdir()} == before
    for name in ("model_config.json", "validation_metrics.json", "test_metrics.json"):
        first, second = read(run_dir, name), read(again, name)
        for key in ("run_id", "created_at"):
            del first[key], second[key]
        assert first == second


def test_run_with_an_id_that_exists_is_refused(dataset, monkeypatch):
    dataset.save()
    monkeypatch.setattr(provenance, "new_run_id", lambda *arguments: "same")
    run_dir = dataset.run()
    before = {path: path.read_bytes() for path in run_dir.iterdir()}
    with pytest.raises(FileExistsError):
        dataset.run()
    assert {path: path.read_bytes() for path in run_dir.iterdir()} == before


def test_run_that_fails_while_saving_has_no_manifest(dataset, monkeypatch):
    def fail(*arguments: Any) -> None:
        raise OSError("disk full")

    dataset.save()
    monkeypatch.setattr(bl, "save_json", fail)
    with pytest.raises(OSError, match="disk full"):
        dataset.run()
    with pytest.raises(FileNotFoundError, match="no run with a manifest"):
        provenance.open_run(dataset.out)


def test_model_that_changes_when_saved_is_refused(dataset, monkeypatch):
    dataset.save()
    other = bl.train_model(make_partition("test"))
    monkeypatch.setattr(bl.joblib, "load", lambda path: other)
    with pytest.raises(bl.ModelError, match="does not give the same predictions"):
        dataset.run()


@pytest.mark.parametrize(("arguments", "final"), [([], False), (["--final-test"], True)])
def test_command_uses_the_test_set_only_with_its_option(
    dataset, monkeypatch, capsys, arguments, final
):
    dataset.save()
    run = bl.run_baseline
    folders = (dataset.datasets, dataset.out)
    monkeypatch.setattr(bl, "run_baseline", lambda *options: run(*options, *folders))
    monkeypatch.setattr("sys.argv", ["baseline", *arguments])
    assert bl.main() == 0
    printed = capsys.readouterr().out
    assert "Validation results" in printed
    assert ("Final test results" in printed) is final


def test_command_reports_a_failure_clearly(monkeypatch, capsys):
    def fail(*arguments: Any) -> None:
        raise bl.ModelError("the reason")

    monkeypatch.setattr(bl, "run_baseline", fail)
    monkeypatch.setattr("sys.argv", ["baseline"])
    assert bl.main() == 1
    assert "Baseline failed: the reason" in capsys.readouterr().out
