"""Train two small neural networks, and select one on validation.

A network passes the nine features through layers of weighted sums. ReLU, which turns
negative numbers into 0, sits between them and lets the network learn bends instead of
only straight lines. The last layer gives one number, the logit, and the sigmoid turns
that into the probability of YES.

Training repeats one step, an "epoch", up to 500 times: predict all training rows, measure
the error, and move every weight a little to reduce it. It stops early if the validation
log loss has not improved for 50 epochs, and goes back to the best epoch.

    artifacts/pytorch/<run_id>/
        model.pt                 weights of the selected network, and its scaler
        model_config.json        layers, settings and features
        candidates.json          both candidates and their validation results
        training_history.json    training and validation log loss after every epoch
        validation_metrics.json  compared with XGBoost, logistic regression and the market
        manifest.json            written last: dataset, code, versions, fingerprints

Validation is used twice here: to choose the epoch, and to choose the network. The results
may therefore be optimistically biased, by an unknown amount.

The test set is never touched. provenance.open_run() is not used for the dataset, because
it fingerprints every partition. The Day 7 folder, which holds test results, is not opened
either: its validation results are also saved in the XGBoost run. There is no option for a
final test.

Run from the project root. The runs are fixed, so there are no options:

    .\\.venv\\Scripts\\python.exe -m app.models.pytorch_model
"""

import argparse
import json
import math
import os
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from torch import nn

from app import provenance
from app.features.build_features import LeakageError
from app.models import baseline, xgboost_model
from app.models.baseline import CLASSES, HIGHER_IS_BETTER, MARKET, MODEL, THRESHOLD, ModelError
from app.models.prepare_dataset import DATASETS_DIR, PREDICTORS, SPLIT_WARNING, TARGET
from app.models.xgboost_model import TIE, XGBOOST, XGBOOST_DIR

PYTORCH_DIR = provenance.PROJECT_ROOT / "artifacts" / "pytorch"
DATASET_RUN = "20261225T212308_097985Z"
XGBOOST_RUN = "20261226T171911_146397Z"

PYTORCH = "pytorch"
SEED = 42

# The sizes of the layers between the nine features and the single output.
CANDIDATES = [[64, 32], [8]]
SETTINGS = {
    "loss": "BCEWithLogitsLoss, without pos_weight",
    "optimizer": "Adam",
    "learning_rate": 0.001,
    "weight_decay": 0.01,  # Pulls weights towards 0, against overfitting.
    "batch": "all training rows",
    "max_epochs": 500,
    "patience": 50,
    "threads": 1,  # One thread, so that every run gives the same model.
}
STOPPING_RULE = "stop after `patience` epochs without a lower validation log loss; keep the best"
SELECTION_RULE = (
    "lowest validation Brier score, then lowest validation log loss, then the fewest parameters"
)
VALIDATION_REUSE = (
    "Validation was used for early stopping and for choosing between the candidates, so these "
    "results may be optimistically biased. The size of any bias is unknown."
)


# --- Step 1: load, without the test set -------------------------------------


def load_dataset(dataset_dir: Path) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Return the manifest, training rows and validation rows, after checking them.

    No other partition is opened, not even to check its fingerprint.
    """
    manifest = json.loads((dataset_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("run_id") != dataset_dir.name:
        raise ModelError(f"{dataset_dir} contains dataset run {manifest.get('run_id')}")
    if manifest.get("complete") is not True or manifest.get("error") is not None:
        raise ModelError(f"dataset {dataset_dir.name} is incomplete or failed")
    if manifest.get("predictors") != PREDICTORS or manifest.get("target") != TARGET:
        raise ModelError(f"dataset {dataset_dir.name} has other predictors than this code expects")
    tables = []
    for name in ("train", "validation"):
        file = f"{name}.parquet"
        saved = manifest["provenance"]["outputs"].get(file)
        if provenance.fingerprint(dataset_dir / file) != saved:
            raise ModelError(f"{file} was changed after it was saved")
        tables.append(baseline.load_partition(dataset_dir, manifest, name))
    train, validation = tables
    baseline.check_later(train, validation, "validation")
    return manifest, train, validation


def load_rivals(xgboost_dir: Path, dataset_dir: Path, validation: pd.DataFrame) -> dict[str, Any]:
    """Return the saved validation results of the earlier models and the market price."""
    _, manifest = provenance.open_run(xgboost_dir.parent, xgboost_dir.name)
    xgboost_model._check_made_from(manifest, dataset_dir, f"XGBoost run {xgboost_dir.name}")
    saved = json.loads((xgboost_dir / "validation_metrics.json").read_text(encoding="utf-8"))
    if saved["partition"] != "validation" or saved["threshold"] != THRESHOLD:
        raise ModelError(f"XGBoost run {xgboost_dir.name} was not scored in the same way")
    rivals = {name: saved["metrics"][name] for name in (XGBOOST, MODEL, MARKET)}

    # The market price needs no model, so this proves that the rows are the same.
    market = baseline.calculate_metrics(validation[TARGET], validation[baseline.PRICE])
    if set(xgboost_model.compare(market, rivals[MARKET]).values()) - {"tie", "undefined"}:
        raise ModelError("the market price does not repeat its saved validation results")
    return rivals


# --- Step 2: the network ----------------------------------------------------


class YesNoNetwork(nn.Module):
    """Scales the features, and returns one logit per market.

    The scaler's numbers are buffers: saved together with the weights, but never trained.
    So the network takes unscaled features, and cannot be used with the wrong scaling.

    It remembers the names of its features, because a saved network may have learned from
    other ones than PREDICTORS lists today.
    """

    def __init__(self, hidden_layers: list[int], features: list[str] = PREDICTORS) -> None:
        super().__init__()
        self.feature_names = list(features)
        size = len(self.feature_names)
        self.register_buffer("mean", torch.zeros(size, dtype=torch.float64))
        self.register_buffer("scale", torch.ones(size, dtype=torch.float64))
        layers: list[nn.Module] = []
        for width in hidden_layers:
            layers += [nn.Linear(size, width), nn.ReLU()]
            size = width
        self.layers = nn.Sequential(*layers, nn.Linear(size, 1))

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.layers(((features - self.mean) / self.scale).float())


def fit_scaler(model: YesNoNetwork, train: pd.DataFrame) -> None:
    """Learn the mean and scale of each feature. Give this the training rows only."""
    scaler = StandardScaler().fit(train[PREDICTORS])
    model.mean.copy_(torch.from_numpy(scaler.mean_))
    model.scale.copy_(torch.from_numpy(scaler.scale_))


def count_parameters(model: nn.Module) -> int:
    """Count the trained numbers, so without the scaler."""
    return sum(parameter.numel() for parameter in model.parameters())


def _features(
    table: pd.DataFrame, device: torch.device, names: list[str] = PREDICTORS
) -> torch.Tensor:
    """Return the named columns as numbers, always in the order of the names."""
    missing = [name for name in names if name not in table.columns]
    if missing:
        raise ModelError(f"columns are missing: {missing}")
    values = table[names].to_numpy(dtype="float64", copy=True)
    return torch.from_numpy(values).to(device)


def predict_yes(model: YesNoNetwork, table: pd.DataFrame) -> np.ndarray:
    """Return the network's probability of YES for each row."""
    model.eval()
    with torch.no_grad():
        logits = model(_features(table, model.mean.device, model.feature_names))
        # float64, because float32 would round a very confident answer to exactly 0 or 1.
        return torch.sigmoid(logits.double()).squeeze(1).cpu().numpy()


# --- Step 3: train ----------------------------------------------------------


def select_device(name: str = "cpu") -> torch.device:
    """Return a device: "cpu", "cuda", or "auto" for CUDA where there is any.

    The experiment uses the CPU. The same seed can give other results on a GPU.
    """
    if name not in ("cpu", "cuda", "auto"):
        raise ModelError(f"unknown device: {name}")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise ModelError("CUDA was asked for, but is not available")
    return torch.device(name)


@contextmanager
def repeatable(device: torch.device) -> Iterator[None]:
    """Fix the seed, threads and algorithms, and put PyTorch's settings back afterwards."""
    threads = torch.get_num_threads()
    deterministic = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    if device.type == "cuda":  # Needed by CUDA for repeatable matrix products.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    try:
        with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
            torch.manual_seed(SEED)
            torch.set_num_threads(SETTINGS["threads"])
            torch.use_deterministic_algorithms(True)
            yield
    finally:
        torch.set_num_threads(threads)
        torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)


def _score(model: YesNoNetwork, table: pd.DataFrame) -> float:
    """Return the log loss, calculated in the same way as in the reports."""
    return float(log_loss(table[TARGET], predict_yes(model, table), labels=CLASSES))


def _copy_state(model: nn.Module) -> dict[str, torch.Tensor]:
    """Copy the weights. state_dict() alone would keep changing during training."""
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def train_candidate(
    train: pd.DataFrame, validation: pd.DataFrame, hidden_layers: list[int], device: torch.device
) -> tuple[YesNoNetwork, dict[str, Any]]:
    """Train one network, and return it as it was at its best epoch, with its history.

    Weights and scaler learn from the training rows only. The validation rows decide when
    to stop and which epoch to keep.
    """
    if set(train[TARGET]) != set(CLASSES):
        raise ModelError("training needs both YES and NO markets")
    history: dict[str, list[float]] = {"training_log_loss": [], "validation_log_loss": []}
    with repeatable(device):
        model = YesNoNetwork(hidden_layers)
        fit_scaler(model, train)
        model.to(device)
        features = _features(train, device)
        target = torch.tensor(train[TARGET].to_numpy(), dtype=torch.float32, device=device)
        target = target.unsqueeze(1)  # One column, like the logits.
        loss_function = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=SETTINGS["learning_rate"],
            weight_decay=SETTINGS["weight_decay"],
        )

        best_loss, best_epoch, best_state = math.inf, 0, _copy_state(model)
        stopped_because = "max_epochs"
        for epoch in range(1, SETTINGS["max_epochs"] + 1):
            model.train()
            optimizer.zero_grad()
            loss = loss_function(model(features), target)
            if not torch.isfinite(loss):
                raise ModelError(f"training failed: the loss is {loss.item()} in epoch {epoch}")
            loss.backward()
            optimizer.step()

            history["training_log_loss"].append(_score(model, train))
            validation_loss = _score(model, validation)
            history["validation_log_loss"].append(validation_loss)
            if validation_loss < best_loss:
                best_loss, best_epoch, best_state = validation_loss, epoch, _copy_state(model)
            elif epoch - best_epoch >= SETTINGS["patience"]:
                stopped_because = "patience"
                break
        model.load_state_dict(best_state)
    model.eval()
    return model, {
        "hidden_layers": hidden_layers,
        "best_epoch": best_epoch,
        "epochs": len(history["validation_log_loss"]),
        "stopped_because": stopped_because,
        **history,
    }


# --- Step 4: select and compare ---------------------------------------------


def select_candidate(results: list[dict[str, Any]]) -> int:
    """Return the position of the best candidate, according to SELECTION_RULE."""
    remaining = list(range(len(results)))
    for metric in ("brier_score", "log_loss"):
        scores = {n: results[n]["validation_metrics"][metric] for n in remaining}
        best = min(scores.values())
        remaining = [n for n in remaining if math.isclose(scores[n], best, abs_tol=TIE)]
    return min(remaining, key=lambda n: results[n]["parameters"])


def evaluate(
    model: YesNoNetwork, validation: pd.DataFrame, rivals: dict[str, Any]
) -> dict[str, Any]:
    """Score the network on validation, next to the saved results of the others."""
    target = validation[TARGET]
    yes = int(target.sum())
    probability = predict_yes(model, validation)
    metrics = {PYTORCH: baseline.calculate_metrics(target, probability), **rivals}
    return {
        "partition": "validation",
        "role": baseline.ROLES["validation"],
        "validation_reuse": VALIDATION_REUSE,
        "rows": len(validation),
        "events": int(validation["event_id"].nunique()),
        "class_distribution": {"no": len(validation) - yes, "yes": yes},
        "threshold": THRESHOLD,
        "metrics": metrics,
        "always_no_accuracy": (len(validation) - yes) / len(validation),
        "markets_predicted_yes": int((probability >= THRESHOLD).sum()),
        "pytorch_compared_with": {
            rival: xgboost_model.compare(metrics[PYTORCH], scores)
            for rival, scores in rivals.items()
        },
        "split_warning": SPLIT_WARNING,
    }


# --- Step 5: save, load and provenance --------------------------------------


def _read_model(
    path: Path, hidden_layers: list[int], features: list[str] = PREDICTORS
) -> YesNoNetwork:
    """Read weights on the CPU. weights_only refuses files that contain other objects."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    model = YesNoNetwork(hidden_layers, features)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def _release(version: str | None) -> str | None:
    """Remove the build from a version: 2.16.0+cpu and 2.16.0+cu132 are both 2.16.0."""
    return version.split("+")[0] if version else None


def load_model(run_dir: Path) -> YesNoNetwork:
    """Load a selected network, if its files are unchanged and PyTorch is the same.

    It may have learned from other features than PREDICTORS lists today. The scaler in
    the weights has to confirm the names and order that the settings give.
    """
    _, manifest = provenance.open_run(run_dir.parent, run_dir.name)
    recorded = manifest.get("provenance", {})
    if not {"model.pt", "model_config.json"} <= recorded.get("outputs", {}).keys():
        raise ModelError(f"run {run_dir.name} has no fingerprint for its model")
    saved = recorded["environment"].get("torch")
    if _release(saved) != _release(torch.__version__):
        raise ModelError(f"the model was saved with torch {saved}, not {torch.__version__}")
    config = json.loads((run_dir / "model_config.json").read_text(encoding="utf-8"))
    model = _read_model(run_dir / "model.pt", config["hidden_layers"], config["features"])
    for name, values in (("training_mean", model.mean), ("training_scale", model.scale)):
        if [config[name].get(feature) for feature in model.feature_names] != values.tolist():
            raise ModelError(
                f"run {run_dir.name} was trained on other features, or in another order, "
                "than its settings say"
            )
    return model


def _record_modules(recorded: dict[str, Any]) -> None:
    """Add this file and the modules it uses, which provenance does not cover."""
    xgboost_model._record_modules(recorded)
    path = Path(__file__).resolve()
    recorded["inputs"] |= provenance.fingerprint_inputs([path])
    recorded["environment"]["torch"] = str(torch.__version__)
    git = recorded["git"]
    if git["commit"] is None:
        return
    try:
        changes = provenance._git(provenance.PROJECT_ROOT, "status", "--porcelain", "--", str(path))
        git["pytorch_code_matches_commit"] = not changes
    except (OSError, subprocess.SubprocessError):
        git["pytorch_code_matches_commit"] = None  # Unknown.
    git["code_matches_commit"] = (
        git["code_matches_commit"] and git["pytorch_code_matches_commit"] is True
    )


# --- Running ----------------------------------------------------------------


def run_selection(
    dataset_dir: Path = DATASETS_DIR / DATASET_RUN,
    xgboost_dir: Path = XGBOOST_DIR / XGBOOST_RUN,
    pytorch_dir: Path = PYTORCH_DIR,
    device_name: str = "cpu",
) -> Path:
    """Train both candidates, save the better one in a new folder, and return the folder."""
    started = datetime.now(timezone.utc)
    device = select_device(device_name)
    dataset, train, validation = load_dataset(dataset_dir)
    rivals = load_rivals(xgboost_dir, dataset_dir, validation)

    recorded = provenance.start_provenance(
        {
            "dataset_run": dataset_dir.name,
            "xgboost_run": xgboost_dir.name,
            "trained_on": "train",
            "stopped_on": "validation",
            "selected_on": "validation",
            "stopping_rule": STOPPING_RULE,
            "selection_rule": SELECTION_RULE,
            "candidates": CANDIDATES,
            "settings": SETTINGS,
            "device": device.type,
            "threshold": THRESHOLD,
        },
        random_seed=SEED,
    )
    dataset_files = ("train.parquet", "validation.parquet", "manifest.json")
    recorded["inputs"] = provenance.fingerprint_inputs(
        [dataset_dir / name for name in dataset_files]
        + [xgboost_dir / name for name in ("validation_metrics.json", "manifest.json")]
    )
    _record_modules(recorded)

    models, histories, results = [], [], []
    for hidden_layers in CANDIDATES:
        model, history = train_candidate(train, validation, hidden_layers, device)
        scores = {
            name: baseline.calculate_metrics(table[TARGET], predict_yes(model, table))
            for name, table in (("training", train), ("validation", validation))
        }
        models.append(model)
        histories.append(history)
        results.append(
            {
                "hidden_layers": hidden_layers,
                "parameters": count_parameters(model),
                "best_epoch": history["best_epoch"],
                "epochs": history["epochs"],
                "stopped_because": history["stopped_because"],
                "validation_metrics": scores["validation"],
                "training_metrics": scores["training"],  # Only to show overfitting.
            }
        )
    chosen = select_candidate(results)
    model = models[chosen].cpu()

    details = {
        "run_id": provenance.new_run_id(started),
        "created_at": started.isoformat(),
        "dataset_run": dataset_dir.name,
        "xgboost_run": xgboost_dir.name,
    }
    yes = int(train[TARGET].sum())
    config = {
        **details,
        "hidden_layers": CANDIDATES[chosen],
        "layers": [str(layer) for layer in model.layers],
        "parameters": results[chosen]["parameters"],
        "best_epoch": results[chosen]["best_epoch"],
        "settings": SETTINGS,
        "seed": SEED,
        "device": device.type,
        "features": PREDICTORS,
        "training_mean": dict(zip(PREDICTORS, model.mean.tolist())),
        "training_scale": dict(zip(PREDICTORS, model.scale.tolist())),
        "threshold": THRESHOLD,
        "training_rows": len(train),
        "training_class_distribution": {"no": len(train) - yes, "yes": yes},
        "imputation_values": dataset["imputation_values"],
        "versions": recorded["environment"],
    }
    comparison = {
        **details,
        "stopping_rule": STOPPING_RULE,
        "selection_rule": SELECTION_RULE,
        "validation_reuse": VALIDATION_REUSE,
        "selected": CANDIDATES[chosen],
        "candidates": results,
    }
    report = {**details, **evaluate(model, validation, rivals)}

    run_dir = provenance.create_run_dir(pytorch_dir, details["run_id"])
    torch.save(_copy_state(model), run_dir / "model.pt")
    reloaded = _read_model(run_dir / "model.pt", CANDIDATES[chosen])
    if not np.array_equal(predict_yes(reloaded, train), predict_yes(model, train)):
        raise ModelError("the saved model does not give the same predictions")
    for name, content in (
        ("model_config.json", config),
        ("candidates.json", comparison),
        ("training_history.json", {**details, "candidates": histories}),
        ("validation_metrics.json", report),
    ):
        baseline._save_strict_json(content, run_dir / name)
    xgboost_model._save_manifest(run_dir, {**details, "test_set_used": False}, recorded)
    return run_dir


# --- Command line -----------------------------------------------------------


def _print_candidates(comparison: dict[str, Any]) -> None:
    print(f"\n{'hidden layers':<15}{'weights':>8}{'epoch':>7}{'Brier':>9}{'log loss':>10}")
    for result in comparison["candidates"]:
        scores, layers = result["validation_metrics"], result["hidden_layers"]
        mark = "   selected" if layers == comparison["selected"] else ""
        print(
            f"{', '.join(map(str, layers)):<15}{result['parameters']:>8}{result['best_epoch']:>7}"
            f"{scores['brier_score']:>9.4f}{scores['log_loss']:>10.4f}{mark}"
        )


def _print_report(report: dict[str, Any]) -> None:
    counts = report["class_distribution"]
    print(f"\n{report['role']}\n{report['validation_reuse']}")
    print(f"{report['rows']} markets, {counts['yes']} YES and {counts['no']} NO")
    print(f"{'':<13}" + "".join(f"{approach:>21}" for approach in report["metrics"]))
    for name in HIGHER_IS_BETTER:
        values = [scores[name] for scores in report["metrics"].values()]
        texts = ["n/a" if value is None else f"{value:.4f}" for value in values]
        print(f"{name:<13}" + "".join(f"{text:>21}" for text in texts))
    print(f"Accuracy of always answering NO: {report['always_no_accuracy']:.4f}")
    print(f"Markets that PyTorch answers YES for: {report['markets_predicted_yes']}")
    for rival, results in report["pytorch_compared_with"].items():
        words = ", ".join(f"{name} {result}" for name, result in results.items())
        print(f"PyTorch compared with {rival}: {words}")


def main() -> int:
    # Without options, this still refuses unknown ones instead of ignoring them.
    argparse.ArgumentParser(description="Train two networks, and select one.").parse_args()
    try:
        run_dir = run_selection()
    except (LeakageError, OSError, ValueError) as error:
        print(f"PyTorch failed: {error}")
        return 1
    print(f"Saved {run_dir}")
    for name, show in (
        ("candidates.json", _print_candidates), ("validation_metrics.json", _print_report),
    ):
        show(json.loads((run_dir / name).read_text(encoding="utf-8")))
    print(f"\nNote: {SPLIT_WARNING}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
