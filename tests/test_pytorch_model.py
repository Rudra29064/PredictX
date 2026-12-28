"""Tests for the PyTorch model. All data here is made up; the real test set is not used."""

import json
import math
import pickle
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from sklearn.preprocessing import StandardScaler

from app import provenance
from app.models import baseline as bl
from app.models import prepare_dataset as prep
from app.models import pytorch_model as pt
from app.models import xgboost_model as xm
from tests.test_baseline import change_manifest, make_partition, read
from tests.test_evaluate_validation import Runs as EarlierRuns

CPU = torch.device("cpu")


class Runs(EarlierRuns):
    """A dataset and an XGBoost run in a temporary folder."""

    def __init__(self, folder: Path) -> None:
        super().__init__(folder)
        self.out = folder / "pytorch"

    def select(self, device: str = "cpu") -> Path:
        return pt.run_selection(self.dataset, self.xgboost, self.out, device)


@pytest.fixture
def quick(monkeypatch: pytest.MonkeyPatch) -> None:
    """Train for a few epochs, where the number does not matter."""
    monkeypatch.setitem(pt.SETTINGS, "max_epochs", 20)


@pytest.fixture
def runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, quick: None) -> Runs:
    monkeypatch.setattr(xm, "FINAL_TEST_RECORDS", tmp_path / "records")
    return Runs(tmp_path)


def train(hidden: list[int] | None = None, **tables: pd.DataFrame) -> tuple[Any, dict[str, Any]]:
    first = tables.get("train", make_partition("train"))
    second = tables.get("validation", make_partition("validation"))
    return pt.train_candidate(first, second, hidden or [8], CPU)


def assert_same_state(first: torch.nn.Module, second: torch.nn.Module) -> None:
    one, two = first.state_dict(), second.state_dict()
    assert one.keys() == two.keys()
    for name in one:
        assert torch.equal(one[name], two[name]), name


# --- The agreed design ---


def test_agreed_runs_candidates_and_settings():
    assert pt.DATASET_RUN == "20261225T212308_097985Z"
    assert pt.XGBOOST_RUN == "20261226T171911_146397Z"
    assert pt.run_selection.__defaults__ == (
        prep.DATASETS_DIR / pt.DATASET_RUN, xm.XGBOOST_DIR / pt.XGBOOST_RUN, pt.PYTORCH_DIR, "cpu",
    )
    assert pt.CANDIDATES == [[64, 32], [8]]
    assert pt.SEED == 42
    settings = {
        "learning_rate": 0.001, "weight_decay": 0.01, "max_epochs": 500, "patience": 50,
        "threads": 1,
    }
    assert pt.SETTINGS.items() >= settings.items()


@pytest.mark.parametrize(
    ("hidden", "layers", "parameters"),
    [
        ([64, 32], ["Linear 12 64", "ReLU", "Linear 64 32", "ReLU", "Linear 32 1"], 2945),
        ([8], ["Linear 12 8", "ReLU", "Linear 8 1"], 113),
    ],
)
def test_layers_and_number_of_parameters(hidden, layers, parameters):
    model = pt.YesNoNetwork(hidden)
    found = [
        f"Linear {layer.in_features} {layer.out_features}"
        if isinstance(layer, torch.nn.Linear) else type(layer).__name__
        for layer in model.layers
    ]
    assert found == layers
    assert pt.count_parameters(model) == parameters


def test_optimizer_and_loss_get_the_agreed_settings(quick, monkeypatch):
    seen = {}
    adam, loss = torch.optim.Adam, torch.nn.BCEWithLogitsLoss
    monkeypatch.setattr(torch.optim, "Adam", lambda p, **o: seen.update(adam=o) or adam(p, **o))
    monkeypatch.setattr(
        torch.nn, "BCEWithLogitsLoss", lambda *a, **o: seen.update(loss=(a, o)) or loss(*a, **o)
    )
    train()
    assert seen == {"adam": {"lr": 0.001, "weight_decay": 0.01}, "loss": ((), {})}


# --- Scaling and feature order ---


def test_scaler_uses_the_training_rows_only(quick):
    table = make_partition("train")
    other = make_partition("validation")
    other[prep.BASE_FEATURES] = other[prep.BASE_FEATURES] * 100
    model, _ = train(train=table, validation=other)
    expected = StandardScaler().fit(table[prep.PREDICTORS])
    np.testing.assert_array_equal(model.mean.numpy(), expected.mean_)
    np.testing.assert_array_equal(model.scale.numpy(), expected.scale_)


def test_scaler_is_saved_but_not_trained():
    model = pt.YesNoNetwork([8])
    assert {"mean", "scale"} <= model.state_dict().keys()
    assert not {"mean", "scale"} & {name for name, _ in model.named_parameters()}


def test_features_are_scaled_and_not_limited():
    """Values far outside the training range must reach the network unchanged."""
    model = pt.YesNoNetwork([8])
    table = make_partition("train")
    pt.fit_scaler(model, table)
    inputs = []
    model.layers.register_forward_hook(lambda module, given, result: inputs.append(given[0]))
    table["price_points"] = 10_000
    pt.predict_yes(model, table)
    expected = (table[prep.PREDICTORS].to_numpy(dtype="float64") - model.mean.numpy()) / (
        model.scale.numpy()
    )
    np.testing.assert_allclose(inputs[0].numpy(), expected, rtol=1e-6)
    assert inputs[0].max() > 100


def test_columns_are_used_by_name_and_not_by_position(quick):
    model, _ = train()
    table = make_partition("validation")
    np.testing.assert_array_equal(
        pt.predict_yes(model, table[table.columns[::-1]]), pt.predict_yes(model, table)
    )
    np.testing.assert_array_equal(
        pt._features(table, CPU).numpy(), table[prep.PREDICTORS].to_numpy(dtype="float64")
    )


def test_prediction_needs_every_column():
    with pytest.raises(bl.ModelError, match="missing.*rolling_mean_3"):
        pt.predict_yes(pt.YesNoNetwork([8]), make_partition("train").drop(columns="rolling_mean_3"))


def test_probability_is_of_yes_and_one_per_row():
    table = make_partition("train")
    model, _ = train(train=table)
    probability = pt.predict_yes(model, table)
    assert probability.shape == (len(table),)
    assert np.corrcoef(probability, table["last_price"])[0, 1] > 0.5


def test_very_confident_answer_is_not_rounded_to_certainty():
    model = pt.YesNoNetwork([8])
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()
        model.layers[-1].bias.fill_(25.0)  # In float32, the sigmoid of 25 is exactly 1.
    probability = pt.predict_yes(model, make_partition("train"))
    assert (probability < 1).all() and (probability > 0.999999).all()


# --- Early stopping and the best checkpoint ---


def script_losses(monkeypatch: pytest.MonkeyPatch, losses: list[float]) -> list[dict[str, Any]]:
    """Replace the validation losses, and return a copy of the weights at every epoch."""
    states: list[dict[str, Any]] = []
    training = make_partition("train")

    def score(model: Any, table: pd.DataFrame) -> float:
        if table["market_id"][0] == training["market_id"][0]:
            return 0.5
        states.append(pt._copy_state(model))
        return losses[len(states) - 1]

    monkeypatch.setattr(pt, "_score", score)
    return states


@pytest.mark.parametrize(
    ("losses", "best", "epochs", "reason"),
    [
        ([0.9, 0.5, 0.6, 0.7, 0.8, 0.1], 2, 5, "patience"),  # 3 epochs without a better one.
        ([0.9, 0.5, 0.6, 0.7, 0.4, 0.5, 0.5, 0.5], 5, 8, "patience"),  # Improves just in time.
        ([0.5, 0.5, 0.5, 0.5, 0.1], 1, 4, "patience"),  # An equal loss is no improvement.
        ([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2], 8, 8, "max_epochs"),
        ([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.5, 0.5], 6, 8, "max_epochs"),
    ],
)
def test_early_stopping_restores_the_best_epoch(monkeypatch, losses, best, epochs, reason):
    monkeypatch.setitem(pt.SETTINGS, "patience", 3)
    monkeypatch.setitem(pt.SETTINGS, "max_epochs", 8)
    states = script_losses(monkeypatch, losses)
    model, history = train()
    assert (history["best_epoch"], history["epochs"]) == (best, epochs)
    assert history["stopped_because"] == reason
    assert history["validation_log_loss"] == losses[:epochs]
    assert len(history["training_log_loss"]) == epochs
    for name, value in model.state_dict().items():
        assert torch.equal(value, states[best - 1][name])
    if best != epochs:
        weights = "layers.0.weight"
        assert not torch.equal(model.state_dict()[weights], states[-1][weights])


def test_stored_checkpoint_does_not_change_with_the_model():
    model = pt.YesNoNetwork([8])
    copy = pt._copy_state(model)
    before = copy["layers.0.weight"].clone()
    with torch.no_grad():
        model.layers[0].weight.add_(1)
    assert torch.equal(copy["layers.0.weight"], before)


def test_best_epoch_really_has_the_lowest_validation_loss():
    validation = make_partition("validation")
    model, history = train([64, 32], validation=validation)
    losses = history["validation_log_loss"]
    assert min(losses) == losses[history["best_epoch"] - 1]
    metrics = bl.calculate_metrics(validation["target"], pt.predict_yes(model, validation))
    assert metrics["log_loss"] == min(losses)


def test_loss_that_is_not_a_number_is_refused(monkeypatch):
    monkeypatch.setattr(pt.YesNoNetwork, "forward", lambda self, x: x[:, :1].float() * math.nan)
    with pytest.raises(bl.ModelError, match="training failed: the loss is nan in epoch 1"):
        train()


def test_training_needs_both_classes():
    with pytest.raises(bl.ModelError, match="needs both YES and NO"):
        train(train=make_partition("train").assign(target=0))


def test_validation_rows_never_change_the_weights(quick):
    """With the same number of epochs, other validation rows give the same weights."""
    pt_states = []
    for flip in (False, True):
        table = make_partition("validation")
        if flip:
            table = table.assign(target=1 - table["target"], last_price=0.5)
        with pytest.MonkeyPatch.context() as patch:
            patch.setitem(pt.SETTINGS, "max_epochs", 1)
            pt_states.append(train(validation=table)[0])
    assert_same_state(*pt_states)


def test_only_training_rows_are_used_with_gradients(quick, monkeypatch):
    rows = []
    forward = pt.YesNoNetwork.forward

    def spy(self: Any, features: torch.Tensor) -> torch.Tensor:
        if torch.is_grad_enabled():
            rows.append(features.numpy().copy())
        return forward(self, features)

    monkeypatch.setattr(pt.YesNoNetwork, "forward", spy)
    train()
    expected = make_partition("train")[prep.PREDICTORS].to_numpy(dtype="float64")
    assert len(rows) == 20  # One full batch per epoch.
    for batch in rows:
        np.testing.assert_array_equal(batch, expected)


# --- Repeatability and devices ---


@pytest.mark.parametrize("hidden", pt.CANDIDATES)
def test_same_seed_gives_the_same_model(quick, hidden):
    first, first_history = train(hidden)
    torch.manual_seed(999)  # Whatever happened before must not matter.
    torch.rand(10)
    second, second_history = train(hidden)
    assert_same_state(first, second)
    assert first_history == second_history


def test_another_seed_gives_another_model(quick, monkeypatch):
    first, _ = train()
    monkeypatch.setattr(pt, "SEED", 43)
    second, _ = train()
    assert not torch.equal(first.layers[0].weight, second.layers[0].weight)


@pytest.mark.parametrize("fails", [False, True])
def test_training_puts_the_settings_of_pytorch_back(fails):
    original, random = torch.get_num_threads(), torch.get_rng_state()
    torch.set_num_threads(3)  # Not 1, so that a forgotten reset is noticed.
    inside = []
    try:
        with pt.repeatable(CPU):
            inside.append((torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()))
            torch.rand(3)
            if fails:
                raise RuntimeError
    except RuntimeError:
        pass
    threads = torch.get_num_threads()
    torch.set_num_threads(original)
    assert inside == [(1, True)]
    assert threads == 3
    assert torch.equal(torch.get_rng_state(), random)
    assert not torch.are_deterministic_algorithms_enabled()


@pytest.mark.parametrize(
    ("name", "available", "expected"),
    [("cpu", True, "cpu"), ("cpu", False, "cpu"), ("auto", True, "cuda"), ("auto", False, "cpu"),
     ("cuda", True, "cuda")],
)
def test_device_choice(monkeypatch, name, available, expected):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: available)
    assert pt.select_device(name).type == expected


def test_impossible_devices_are_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(bl.ModelError, match="CUDA was asked for"):
        pt.select_device("cuda")
    with pytest.raises(bl.ModelError, match="unknown device"):
        pt.select_device("tpu")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="this computer has no CUDA")
def test_model_trained_on_cuda_loads_on_the_cpu(runs):
    model = pt.load_model(runs.select("cuda"))
    assert {value.device.type for value in model.state_dict().values()} == {"cpu"}


# --- Selection ---


def result(parameters: int, brier: float, loss: float) -> dict[str, Any]:
    return {
        "parameters": parameters, "validation_metrics": {"brier_score": brier, "log_loss": loss},
    }


@pytest.mark.parametrize(
    ("results", "expected"),
    [
        ([result(89, 0.20, 0.1), result(2753, 0.19, 0.9)], 1),  # Brier score first.
        ([result(89, 0.200001, 0.1), result(2753, 0.2, 0.9)], 1),  # A real difference.
        ([result(89, 0.2, 0.5), result(2753, 0.2 + 1e-15, 0.4)], 1),  # Then log loss.
        ([result(2753, 0.2, 0.4), result(89, 0.2, 0.4)], 1),  # Then fewer parameters.
    ],
)
def test_selection_rule(results, expected):
    assert pt.select_candidate(results) == expected


def test_saved_files_describe_the_selected_candidate(runs):
    run_dir = runs.select()
    comparison = read(run_dir, "candidates.json")
    config, report = read(run_dir, "model_config.json"), read(run_dir, "validation_metrics.json")
    history = read(run_dir, "training_history.json")["candidates"]
    results = comparison["candidates"]
    assert [each["hidden_layers"] for each in results] == pt.CANDIDATES
    assert [each["parameters"] for each in results] == [2945, 113]
    chosen = results[pt.select_candidate(results)]
    assert comparison["selected"] == config["hidden_layers"] == chosen["hidden_layers"]
    assert report["metrics"]["pytorch"] == chosen["validation_metrics"]
    for each, epochs in zip(results, history):
        assert each["validation_metrics"]["log_loss"] == min(epochs["validation_log_loss"])
        assert each["epochs"] == len(epochs["validation_log_loss"])
    assert config["features"] == prep.PREDICTORS
    expected = StandardScaler().fit(runs.project.tables["train"][prep.PREDICTORS])
    assert list(config["training_mean"].values()) == expected.mean_.tolist()
    assert list(config["training_scale"].values()) == expected.scale_.tolist()


def test_report_uses_the_saved_results_and_discloses_the_reuse(runs):
    run_dir = runs.select()
    report = read(run_dir, "validation_metrics.json")
    saved = read(runs.xgboost, "validation_metrics.json")["metrics"]
    assert list(report["metrics"]) == [
        "pytorch", "xgboost", "logistic_regression", "market_price",
    ]
    for rival, scores in saved.items():
        assert report["metrics"][rival] == scores
        assert report["pytorch_compared_with"][rival] == xm.compare(
            report["metrics"]["pytorch"], scores
        )
    for content in (report, read(run_dir, "candidates.json")):
        assert "early stopping" in content["validation_reuse"]
        assert "optimistically biased" in content["validation_reuse"]


# --- Saving and loading ---


def test_reloaded_model_is_identical(runs):
    run_dir = runs.select()
    loaded = pt.load_model(run_dir)
    tables = runs.project.tables
    fresh, _ = pt.train_candidate(
        tables["train"], tables["validation"], read(run_dir, "model_config.json")["hidden_layers"],
        CPU,
    )
    assert_same_state(loaded, fresh)
    for name in ("train", "validation"):
        np.testing.assert_array_equal(
            pt.predict_yes(loaded, tables[name]), pt.predict_yes(fresh, tables[name])
        )


def test_file_holds_only_tensors(runs):
    state = torch.load(runs.select() / "model.pt", weights_only=True)
    assert all(isinstance(value, torch.Tensor) for value in state.values())
    assert {"mean", "scale"} <= state.keys()


def test_file_that_could_run_code_is_refused(tmp_path):
    class Harmful:
        def __reduce__(self) -> tuple[Any, tuple[str]]:
            return (pytest.fail, ("the file ran code",))

    torch.save({"mean": Harmful()}, tmp_path / "model.pt")
    with pytest.raises(pickle.UnpicklingError):
        pt._read_model(tmp_path / "model.pt", [8])


@pytest.mark.parametrize("change", ["remove", "add", "shape"])
def test_weights_that_do_not_fit_are_refused(tmp_path, change):
    state = pt._copy_state(pt.YesNoNetwork([8]))
    if change == "remove":
        del state["mean"]
    elif change == "add":
        state["other"] = torch.zeros(1)
    path = tmp_path / "model.pt"
    torch.save(state, path)
    with pytest.raises(RuntimeError, match="Error.* loading state_dict"):
        pt._read_model(path, [16] if change == "shape" else [8])


@pytest.mark.parametrize("name", ["model.pt", "model_config.json"])
def test_changed_file_is_never_loaded(runs, monkeypatch, name):
    run_dir = runs.select()
    (run_dir / name).write_bytes(b"something else")
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("it was loaded"))
    with pytest.raises(ValueError, match=f"changed after it was saved.*{name}"):
        pt.load_model(run_dir)


def test_unsuitable_saved_models_are_refused(runs):
    run_dir = runs.select()
    manifest = (run_dir / "manifest.json").read_text()

    change_manifest(run_dir, lambda m: m["provenance"]["environment"].update(torch="0.1.0"))
    with pytest.raises(bl.ModelError, match="saved with torch 0.1.0"):
        pt.load_model(run_dir)

    (run_dir / "manifest.json").write_text(manifest)
    change_manifest(run_dir, lambda m: m["provenance"]["outputs"].pop("model.pt"))
    with pytest.raises(bl.ModelError, match="no fingerprint"):
        pt.load_model(run_dir)

    (run_dir / "manifest.json").write_text(manifest)
    config = read(run_dir, "model_config.json")
    config["features"] = config["features"][::-1]
    path = run_dir / "model_config.json"
    path.write_text(json.dumps(config))
    change_manifest(
        run_dir,
        lambda m: m["provenance"]["outputs"].update({path.name: provenance.fingerprint(path)}),
    )
    with pytest.raises(bl.ModelError, match="other features, or in another order"):
        pt.load_model(run_dir)


def test_network_with_other_features_uses_its_own_names_and_order(tmp_path):
    """The saved models learned from 9 features, and PREDICTORS now lists 12."""
    names = ["price_points", "last_price"]
    model = pt.YesNoNetwork([8], names)
    model.scale.copy_(torch.tensor([10.0, 1.0]))
    torch.save(pt._copy_state(model), tmp_path / "model.pt")
    loaded = pt._read_model(tmp_path / "model.pt", [8], names)
    table = make_partition("train")
    inputs = []
    loaded.layers.register_forward_hook(lambda module, given, result: inputs.append(given[0]))
    np.testing.assert_array_equal(pt.predict_yes(loaded, table), pt.predict_yes(model, table))
    np.testing.assert_allclose(inputs[0].numpy(), table[names] / [10, 1], rtol=1e-6)
    with pytest.raises(RuntimeError, match="size mismatch"):
        pt._read_model(tmp_path / "model.pt", [8])


def test_other_build_of_the_same_pytorch_is_accepted(runs):
    run_dir = runs.select()
    build = f"{torch.__version__.split('+')[0]}+other"
    change_manifest(run_dir, lambda m: m["provenance"]["environment"].update(torch=build))
    pt.load_model(run_dir)


def test_model_that_changes_when_saved_is_refused(runs, monkeypatch):
    monkeypatch.setattr(pt, "_read_model", lambda path, hidden: pt.YesNoNetwork(hidden))
    with pytest.raises(bl.ModelError, match="does not give the same predictions"):
        runs.select()


# --- The test set is never touched ---


def test_works_without_the_test_set_and_the_day_7_folder(runs):
    """If they are gone, nothing can have opened them, not even to check them."""
    (runs.dataset / "test.parquet").unlink()
    shutil.rmtree(runs.logistic)
    manifest = read(runs.select(), "manifest.json")
    assert manifest["test_set_used"] is False
    assert not {Path(name).name for name in manifest["provenance"]["inputs"]} & {
        "test.parquet", "test_metrics.json",
    }


def test_only_two_partitions_are_opened_or_fingerprinted(runs, monkeypatch):
    opened = []
    read_parquet, fingerprint = pd.read_parquet, provenance.fingerprint
    monkeypatch.setattr(
        pd, "read_parquet", lambda path: opened.append(Path(path).name) or read_parquet(path)
    )
    monkeypatch.setattr(
        provenance, "fingerprint", lambda path: opened.append(path.name) or fingerprint(path)
    )
    runs.select()
    assert {name for name in opened if name.endswith(".parquet")} == {
        "train.parquet", "validation.parquet",
    }
    assert "test_metrics.json" not in opened


def test_no_other_model_is_trained_and_no_final_test_is_run(runs, monkeypatch):
    def forbidden(*arguments: Any, **options: Any) -> None:
        pytest.fail("this must not be used")

    monkeypatch.setattr(xm.XGBClassifier, "fit", forbidden)
    monkeypatch.setattr(bl.Pipeline, "fit", forbidden)
    for module, name in (
        (bl, "run_baseline"), (bl, "load_model"), (xm, "run_selection"), (xm, "run_final_test"),
    ):
        monkeypatch.setattr(module, name, forbidden)
    runs.select()
    assert not xm.FINAL_TEST_RECORDS.exists()


@pytest.mark.parametrize("option", ["--final-test", "--dataset-run"])
def test_command_has_no_options(monkeypatch, option):
    monkeypatch.setattr(pt, "run_selection", lambda: pytest.fail("it started"))
    monkeypatch.setattr("sys.argv", ["pytorch_model", option])
    with pytest.raises(SystemExit):
        pt.main()


# --- Checking the inputs ---


@pytest.mark.parametrize("name", ["train", "validation"])
def test_changed_partition_is_refused(runs, name):
    table = runs.project.tables[name]
    table.assign(target=1 - table["target"]).to_parquet(runs.dataset / f"{name}.parquet")
    with pytest.raises(bl.ModelError, match=f"{name}.parquet was changed"):
        runs.select()
    assert not runs.out.exists()


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"run_id": "other"}, "contains dataset run other"),
        ({"complete": False}, "incomplete or failed"),
        ({"error": "failed"}, "incomplete or failed"),
        ({"predictors": prep.PREDICTORS[::-1]}, "other predictors"),
        ({"target": "other"}, "other predictors"),
    ],
)
def test_unsuitable_dataset_is_refused(runs, changes, message):
    change_manifest(runs.dataset, lambda m: m.update(changes))
    with pytest.raises(bl.ModelError, match=message):
        runs.select()


def test_market_shared_with_training_is_refused(tmp_path):
    train_rows, validation = make_partition("train"), make_partition("validation")
    validation.loc[0, "market_id"] = train_rows.loc[0, "market_id"]
    run = tmp_path / "d1"
    run.mkdir()
    train_rows.to_parquet(run / "train.parquet", index=False)
    validation.to_parquet(run / "validation.parquet", index=False)
    manifest = {
        "run_id": "d1", "complete": True, "error": None, "predictors": prep.PREDICTORS,
        "target": "target", "rows_saved": {"train": 40, "validation": 40},
        "provenance": {
            "outputs": {path.name: provenance.fingerprint(path) for path in run.iterdir()}
        },
    }
    (run / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(bl.ModelError, match="validation shares market_id values"):
        pt.load_dataset(run)


def test_xgboost_run_from_another_dataset_is_refused(runs):
    change_manifest(runs.xgboost, lambda m: m.update(dataset_run="d0"))
    with pytest.raises(bl.ModelError, match="XGBoost run .* was not made from dataset d1"):
        runs.select()


def test_changed_rival_results_are_refused(runs):
    path = runs.xgboost / "validation_metrics.json"
    path.write_text(path.read_text().replace("validation", "Validation"))
    with pytest.raises(ValueError, match="changed after it was saved.*validation_metrics.json"):
        runs.select()


def test_rival_results_from_other_rows_are_refused(runs):
    path = runs.xgboost / "validation_metrics.json"
    report = read(runs.xgboost, path.name)
    report["metrics"]["market_price"]["brier_score"] += 1e-6
    path.write_text(json.dumps(report))
    change_manifest(
        runs.xgboost,
        lambda m: m["provenance"]["outputs"].update({path.name: provenance.fingerprint(path)}),
    )
    with pytest.raises(bl.ModelError, match="market price does not repeat"):
        runs.select()


# --- Provenance ---


def test_manifest_records_inputs_code_versions_and_outputs(runs):
    run_dir = runs.select()
    manifest = read(run_dir, "manifest.json")
    recorded = manifest["provenance"]
    assert {Path(name).name for name in recorded["inputs"]} == {
        "train.parquet", "validation.parquet", "manifest.json", "validation_metrics.json",
        "pytorch_model.py", "xgboost_model.py", "baseline.py", "prepare_dataset.py",
    }
    assert set(recorded["outputs"]) == {
        "model.pt", "model_config.json", "candidates.json", "training_history.json",
        "validation_metrics.json",
    }
    assert set(recorded["outputs"]) == {path.name for path in run_dir.iterdir()} - {
        "manifest.json"
    }
    assert recorded["environment"]["torch"] == torch.__version__
    assert recorded["random_seed"] == 42
    assert recorded["configuration"]["device"] == "cpu"
    assert provenance.rebuild_problems(manifest) == []
    provenance.open_run(run_dir.parent, run_dir.name)


def test_run_that_fails_while_saving_has_no_manifest(runs, monkeypatch):
    save = bl._save_strict_json

    def fail(content: Any, path: Path) -> None:
        if path.name == "validation_metrics.json":
            raise OSError("disk full")
        save(content, path)

    monkeypatch.setattr(bl, "_save_strict_json", fail)
    with pytest.raises(OSError, match="disk full"):
        runs.select()
    (run_dir,) = runs.out.iterdir()
    assert (run_dir / "model.pt").exists() and not (run_dir / "manifest.json").exists()


def test_second_run_is_identical_in_a_new_folder(runs):
    first = runs.select()
    before = {path: path.read_bytes() for path in first.iterdir()}
    second = runs.select()
    assert first != second
    assert {path: path.read_bytes() for path in first.iterdir()} == before
    assert_same_state(pt.load_model(first), pt.load_model(second))
    for name in ("candidates.json", "training_history.json"):
        assert read(first, name)["candidates"] == read(second, name)["candidates"]


@pytest.mark.parametrize(("changes", "matches"), [("", True), ("?? pytorch_model.py", False)])
def test_uncommitted_code_never_counts_as_matching(monkeypatch, changes, matches):
    def git(root: Path, *arguments: str) -> str:
        return changes if arguments[-1].endswith("pytorch_model.py") else ""

    monkeypatch.setattr(provenance, "_git", git)
    recorded = {
        "inputs": {}, "environment": {}, "git": {"commit": "abc", "code_matches_commit": True},
    }
    pt._record_modules(recorded)
    assert recorded["git"]["pytorch_code_matches_commit"] is matches
    assert recorded["git"]["code_matches_commit"] is matches


# --- Command line ---


def test_command_shows_both_candidates_and_the_disclosure(runs, monkeypatch, capsys):
    run_dir = runs.select()
    monkeypatch.setattr(pt, "run_selection", lambda: run_dir)
    monkeypatch.setattr("sys.argv", ["pytorch_model"])
    assert pt.main() == 0
    printed = capsys.readouterr().out
    assert printed.count("   selected") == 1
    for text in ("64, 32", "2945", "optimistically biased", "PyTorch compared with market_price"):
        assert text in printed


def test_command_reports_a_failure_clearly(monkeypatch, capsys):
    def fail() -> None:
        raise bl.ModelError("the reason")

    monkeypatch.setattr(pt, "run_selection", fail)
    monkeypatch.setattr("sys.argv", ["pytorch_model"])
    assert pt.main() == 1
    assert "PyTorch failed: the reason" in capsys.readouterr().out
