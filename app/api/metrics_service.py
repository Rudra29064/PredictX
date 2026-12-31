
"""Read saved validation metrics for the PredictX API."""

import json
from pathlib import Path

from app.api.schemas import (
    MetricValues,
    MetricsResponse,
    ModelMetrics,
)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_RUNS = {
    "logistic_regression": (
        "baseline",
        "20261225T215024_780040Z",
    ),
    "xgboost": (
        "xgboost",
        "20261226T171911_146397Z",
    ),
    "pytorch": (
        "pytorch",
        "20261227T165023_648449Z",
    ),
}

EXPECTED_TEST_SET_USED = {
    "logistic_regression": True,
    "xgboost": False,
    "pytorch": False,
}


class MetricsDataError(Exception):
    """Raised when saved validation metrics are unavailable or invalid."""


def _read_validation_metrics(
    model_name: str,
    artifact_directory: str,
    run_id: str,
) -> dict:
    """Read one model's saved validation metrics."""

    metrics_path = (
        PROJECT_ROOT
        / "artifacts"
        / artifact_directory
        / run_id
        / "validation_metrics.json"
    )

    manifest_path = metrics_path.parent / "manifest.json"

    try:
        with metrics_path.open("r", encoding="utf-8") as file:
            metrics_data = json.load(file)

        with manifest_path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)

    except (OSError, json.JSONDecodeError) as exc:
        raise MetricsDataError(
            f"Could not read validation artifacts for {model_name}."
        ) from exc

    if not manifest.get("complete"):
        raise MetricsDataError(
            f"The artifact run for {model_name} is incomplete."
        )

    if metrics_data.get("run_id") != run_id:
        raise MetricsDataError(
            f"The validation metrics run ID for {model_name} does not match."
        )

    if manifest.get("run_id") != run_id:
        raise MetricsDataError(
            f"The manifest run ID for {model_name} does not match."
        )

    if metrics_data.get("partition") != "validation":
        raise MetricsDataError(
            f"The metrics for {model_name} are not validation results."
        )

    if manifest.get("dataset_run") != metrics_data.get("dataset_run"):
        raise MetricsDataError(
            f"The dataset run does not match for {model_name}."
        )

    expected_test_usage = EXPECTED_TEST_SET_USED[model_name]

    if manifest.get("test_set_used") is not expected_test_usage:
        raise MetricsDataError(
            f"Test-set provenance does not match the expected value "
            f"for {model_name}."
    )

    return metrics_data


def get_validation_metrics() -> MetricsResponse:
    """Build the model comparison from saved validation results only."""

    reference_data = _read_validation_metrics(
        "logistic_regression",
        *MODEL_RUNS["logistic_regression"],
    )

    dataset_run = reference_data["dataset_run"]
    rows = reference_data["rows"]
    events = reference_data["events"]
    class_distribution = reference_data["class_distribution"]

    baseline_values = reference_data["metrics"]["market_price"]

    models = []

    for model_name, (directory, run_id) in MODEL_RUNS.items():
        data = (
            reference_data
            if model_name == "logistic_regression"
            else _read_validation_metrics(model_name, directory, run_id)
        )

        if (
            data.get("dataset_run") != dataset_run
            or data.get("rows") != rows
            or data.get("events") != events
            or data.get("class_distribution") != class_distribution
        ):
            raise MetricsDataError(
                f"{model_name} was evaluated on a different validation dataset."
            )

        values = data["metrics"].get(model_name)

        if values is None:
            raise MetricsDataError(
                f"Validation metrics for {model_name} are missing."
            )

        models.append(
            ModelMetrics(
                model_name=model_name,
                model_version=run_id,
                dataset_run=dataset_run,
                accuracy=values["accuracy"],
                brier_score=values["brier_score"],
                log_loss=values["log_loss"],
                roc_auc=values["roc_auc"],
            )
        )

    caveats = [
        (
            "The Logistic Regression manifest records test_set_used=true. "
            "Its test metrics are not exposed by this API."
        ),
        (
            "PyTorch used validation for early stopping and model selection; "
            "its validation metrics may be optimistically biased."
        ),
        (
            "These models were trained on an older dataset and have not been "
            "retrained on the 463 markets in the current SQLite database."
        ),
    ]

    return MetricsResponse(
        evaluation_dataset=dataset_run,
        validation_markets=rows,
        validation_events=events,
        class_distribution=class_distribution,
        market_price_baseline=MetricValues(**baseline_values),
        evaluation_caveats=caveats,
        split_warning=reference_data["split_warning"],
        models=models,
    )
