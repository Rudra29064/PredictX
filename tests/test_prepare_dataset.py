"""Tests for dataset preparation. All data here is made up."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from app import provenance
from app.data import collect_price_history as ph
from app.features import build_features as bf
from app.models import prepare_dataset as prep

DAYS = ["2025-05-25", "2025-05-26", "2025-05-27", "2025-05-28", "2025-05-29", "2025-05-30"]
NAN = float("nan")


def make_features() -> pd.DataFrame:
    """Two markets a day for six days, sharing one event a day. Market 0 has a short history."""
    count = 2 * len(DAYS)
    number = np.arange(count)
    table = pd.DataFrame(
        {
            "market_id": [str(100 + n) for n in number],
            "event_id": [str(10 + n // 2) for n in number],
            "prediction_time": [
                pd.Timestamp(f"{DAYS[n // 2]}T12:00", tz="UTC") for n in number
            ],
            "last_price": 0.05 + number * 0.05,
            "price_change_24h": number * 0.01 - 0.05,
            "rolling_mean_3": 0.04 + number * 0.05,
            "rolling_mean_7": 0.03 + number * 0.05,
            "rolling_std_3": number * 0.01,
            "rolling_std_7": number * 0.02,
            "price_points": 20 + number,
            "price_history_days": (19 + number) / 2,
        }
    )
    table.loc[0, prep.IMPUTED_COLUMNS] = NAN
    table.loc[0, "price_points"] = 2
    return table


def make_labels(features: pd.DataFrame | None = None) -> pd.DataFrame:
    """The first market of each event resolved YES, four days after prediction time."""
    features = make_features() if features is None else features
    yes = np.arange(len(features)) % 2 == 0
    outcome = np.where(yes, "Yes", "No")
    table = pd.DataFrame(
        {
            "market_id": features["market_id"],
            "event_id": features["event_id"],
            "condition_id": "0x" + features["market_id"],
            "yes_won": yes,
            "winning_outcome": outcome,
            "winning_token_id": "1",
            "closed_time": features["prediction_time"] + pd.Timedelta(days=4),
            "verification_source": ph.VERIFICATION_SOURCE,
            "verified_token_id": "1",
            "verified_final_price": yes.astype(float),
            "evidence_file": "run/tokens/batch_0001.json",
            "evidence_requested_at": "2026-01-01T00:00:00+00:00",
            "gamma_resolution_status": "resolved",
            "gamma_winning_outcome": outcome,
        }
    )
    return table[ph.LABEL_COLUMNS]


class Inputs:
    """Saved feature and price runs in a temporary folder, and a way to use them."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.out = folder / "datasets"

    def save(
        self, features: pd.DataFrame, labels: pd.DataFrame, features_run: str = "f1", **changes: Any
    ) -> None:
        prices = self.folder / "prices" / "p1"
        prices.mkdir(parents=True, exist_ok=True)
        labels.to_parquet(prices / "labels.parquet")
        self.write_manifest(prices, "labels.parquet", {})
        run = self.folder / "features" / features_run
        run.mkdir(parents=True)
        features.to_parquet(run / "features.parquet")
        inputs = provenance.fingerprint_inputs([prices / "manifest.json"])
        self.write_manifest(
            run, "features.parquet", {"price_history_run": "p1"} | changes, inputs
        )

    @staticmethod
    def write_manifest(
        run: Path, output: str, changes: dict[str, Any], inputs: dict[str, str] | None = None
    ) -> None:
        recorded = {
            "inputs": inputs or {}, "outputs": {output: provenance.fingerprint(run / output)},
        }
        manifest = {"complete": True, "error": None, "provenance": recorded} | changes
        (run / "manifest.json").write_text(json.dumps(manifest))

    def prepare(self, features_run: str | None = None, prices_run: str | None = None) -> Path:
        return prep.prepare_dataset(
            features_run, prices_run, self.folder / "features", self.folder / "prices", self.out
        )


@pytest.fixture
def inputs(tmp_path: Path) -> Inputs:
    return Inputs(tmp_path)


@pytest.fixture
def run_dir(inputs: Inputs) -> Path:
    inputs.save(make_features(), make_labels())
    return inputs.prepare()


def read(run_dir: Path) -> dict[str, pd.DataFrame]:
    return {name: pd.read_parquet(run_dir / f"{name}.parquet") for name in prep.SPLITS}


def joined() -> pd.DataFrame:
    return prep.join_labels(make_features(), make_labels())


# --- Target and join ---


def test_target_is_1_for_yes_and_0_for_no_whatever_the_order():
    labels = make_labels()
    table = prep.join_labels(make_features(), labels.sample(frac=1, random_state=3))
    assert table["target"].dtype == "int64"
    expected = labels.set_index("market_id")["yes_won"].astype(int).to_dict()
    assert table.set_index("market_id")["target"].to_dict() == expected
    assert set(expected.values()) == {0, 1}


def test_feature_values_stay_with_their_market():
    table = joined().set_index("market_id")
    original = make_features().set_index("market_id")
    pd.testing.assert_frame_equal(
        table[prep.BASE_FEATURES], original.loc[table.index, prep.BASE_FEATURES]
    )


@pytest.mark.parametrize("side", ["features", "labels"])
def test_market_without_a_partner_is_refused(side):
    features, labels = make_features(), make_labels()
    if side == "features":
        labels = labels.iloc[1:]
    else:
        features = features.iloc[1:]
    with pytest.raises(prep.DatasetError, match=r"only features or only a label: \['100'\]"):
        prep.join_labels(features, labels)


def test_duplicate_market_in_features_is_refused():
    features = make_features()
    with pytest.raises(bf.InvalidFeatureError, match="duplicate rows"):
        prep.join_labels(pd.concat([features, features.iloc[:1]]), make_labels())


def test_duplicate_market_in_labels_is_refused():
    labels = make_labels()
    with pytest.raises(prep.DatasetError, match="duplicate market IDs"):
        prep.join_labels(make_features(), pd.concat([labels, labels.iloc[:1]]))


def test_different_markets_with_equal_features_are_kept():
    features = make_features()
    features.loc[3, prep.BASE_FEATURES] = features.loc[2, prep.BASE_FEATURES]
    features["price_points"] = features["price_points"].astype("int64")
    assert len(prep.join_labels(features, make_labels())) == len(features)


def test_event_id_mismatch_is_refused():
    labels = make_labels()
    labels.loc[4, "event_id"] = "99"
    with pytest.raises(prep.DatasetError, match=r"different event IDs: \['104'\]"):
        prep.join_labels(make_features(), labels)


# --- Labels ---


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("gamma_resolution_status", "proposed", "are not resolved"),
        ("verification_source", "a guess", "another verification source"),
        ("verified_final_price", 0.0, "payout that disagrees"),
        ("verified_final_price", 0.5, "payout that disagrees"),
        ("winning_outcome", "No", "name another winner"),
        ("gamma_winning_outcome", "No", "name another winner"),
        ("yes_won", False, "payout that disagrees"),
    ],
)
def test_unresolved_or_contradicting_label_is_refused(column, value, message):
    labels = make_labels()
    labels.loc[0, column] = value
    with pytest.raises(prep.DatasetError, match=f"{message}, such as market 100"):
        prep.validate_labels(labels)


@pytest.mark.parametrize("values", [1, 2, 0.5, "Yes"])
def test_label_that_is_not_true_or_false_is_refused(values):
    with pytest.raises(prep.DatasetError, match="yes_won must be true or false"):
        prep.validate_labels(make_labels().assign(yes_won=values))


@pytest.mark.parametrize("column", ["yes_won", "gamma_resolution_status", "closed_time"])
def test_missing_label_value_is_refused(column):
    labels = make_labels()
    labels[column] = labels[column].astype("object").where(labels.index != 0, None)
    with pytest.raises(prep.DatasetError, match=f"missing values in.*{column}"):
        prep.validate_labels(labels)


def test_labels_with_other_columns_are_refused():
    with pytest.raises(prep.DatasetError, match="columns.*'extra'"):
        prep.validate_labels(make_labels().assign(extra=1))
    with pytest.raises(prep.DatasetError, match="columns.*'closed_time'"):
        prep.validate_labels(make_labels().drop(columns="closed_time"))


# --- Predictors ---


def test_predictors_are_exactly_the_twelve_agreed_ones():
    assert prep.PREDICTORS == [
        "last_price",
        "price_change_24h",
        "rolling_mean_3",
        "rolling_mean_7",
        "rolling_std_3",
        "rolling_std_7",
        "price_points",
        "price_change_24h_missing",
        "rolling_mean_3_missing",
        "rolling_mean_7_missing",
        "rolling_std_3_missing",
        "rolling_std_7_missing",
    ]


def test_saved_columns_are_metadata_predictors_and_target(run_dir):
    for table in read(run_dir).values():
        assert list(table.columns) == [
            "market_id", "event_id", "prediction_time", *prep.PREDICTORS, "target"
        ]
        assert all(pd.api.types.is_numeric_dtype(table[name]) for name in prep.PREDICTORS)


@pytest.mark.parametrize("name", ["volume", "yes_won", "closed_time", "an_unknown_column"])
def test_unexpected_feature_column_is_refused(name):
    with pytest.raises(bf.LeakageError, match=name):
        prep.join_labels(make_features().assign(**{name: 1}), make_labels())


@pytest.mark.parametrize(
    "name", ["yes_won", "closed_time", "market_id", "event_id", "prediction_time", "target"]
)
def test_label_or_metadata_can_never_be_a_predictor(monkeypatch, name):
    monkeypatch.setattr(prep, "PREDICTORS", [*prep.PREDICTORS, name])
    with pytest.raises(bf.LeakageError, match=f"not allowed as predictors.*{name}"):
        prep.check_dataset(pd.DataFrame())


@pytest.mark.parametrize("column", ["closed_time", "price_history_days"])
def test_finished_table_with_another_column_is_refused(run_dir, column):
    table = read(run_dir)["train"].assign(**{column: 1})
    with pytest.raises(bf.LeakageError, match=column):
        prep.check_dataset(table)


@pytest.mark.parametrize("bad", [NAN, float("inf")])
def test_finished_table_must_be_filled_and_finite(run_dir, bad):
    table = read(run_dir)["train"].assign(rolling_mean_7=bad)
    with pytest.raises(prep.DatasetError, match="missing or infinite"):
        prep.check_dataset(table)


@pytest.mark.parametrize("bad", [7.0, -0.1, float("inf"), NAN])
def test_impossible_feature_value_is_refused(bad):
    features = make_features()
    features.loc[5, "last_price"] = bad
    with pytest.raises(bf.InvalidFeatureError, match="last_price"):
        prep.join_labels(features, make_labels())


# --- Missing values ---


def with_gaps(*rows: int) -> pd.DataFrame:
    """These rows, as well as row 0, have fewer than 3 eligible prices."""
    features = make_features()
    features.loc[list(rows), prep.IMPUTED_COLUMNS] = NAN
    features.loc[list(rows), "price_points"] = 2
    return features


def test_medians_come_from_training_rows_only(inputs):
    features = with_gaps(4, 9)  # One in validation, and one in test.
    features.loc[3, prep.IMPUTED_COLUMNS] = 0.9  # So that the mean is not the median.
    inputs.save(features, make_labels())
    run_dir = inputs.prepare()
    tables = read(run_dir)
    # By hand: training rows 1, 2 and 3 have values, so the median is that of row 2.
    expected = {
    "price_change_24h": -0.03,
    "rolling_mean_3": 0.14,
    "rolling_mean_7": 0.13,
    "rolling_std_3": 0.02,
    "rolling_std_7": 0.04,
}
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["imputation_values"] == pytest.approx(expected)
    for name, market in (("train", "100"), ("validation", "104"), ("test", "109")):
        row = tables[name].set_index("market_id").loc[market]
        for column, value in expected.items():
            assert row[column] == pytest.approx(value)
            assert row[f"{column}_missing"] == 1


def test_validation_and_test_values_cannot_change_the_medians(inputs):
    inputs.save(make_features(), make_labels())
    changed = make_features()
    changed.loc[4:, prep.IMPUTED_COLUMNS] = 0.99
    inputs.save(changed, make_labels(), features_run="f2")
    first, second = (
        json.loads((inputs.prepare(run) / "manifest.json").read_text())["imputation_values"]
        for run in ("f1", "f2")
    )
    assert first == second


def test_indicators_mark_only_replaced_values_and_others_are_unchanged(run_dir):
    table = pd.concat(read(run_dir).values()).set_index("market_id")
    for indicator in prep.INDICATORS.values():
        assert table.index[table[indicator] == 1].tolist() == ["100"]
        assert set(table[indicator]) == {0, 1}
    original = make_features().set_index("market_id").loc[table.index]
    rest = table.index != "100"
    pd.testing.assert_frame_equal(
        table.loc[rest, prep.BASE_FEATURES], original.loc[rest, prep.BASE_FEATURES]
    )


def test_gap_in_a_feature_without_an_indicator_is_refused():
    table = joined()
    table.loc[5, "last_price"] = NAN
    medians = prep.fit_medians(table)

    with pytest.raises(prep.DatasetError, match="last_price.*no indicator column"):
        prep.impute(table, medians)


def test_column_without_any_training_value_is_refused():
    with pytest.raises(prep.DatasetError, match="no training values.*rolling_std_7"):
        prep.fit_medians(joined().assign(rolling_std_7=NAN))


def test_impute_does_not_change_its_input():
    table = joined()
    before = table.copy()
    prep.impute(table, prep.fit_medians(table))
    pd.testing.assert_frame_equal(table, before)


# --- Splitting ---


def test_partitions_follow_the_dates_in_order(run_dir):
    tables = read(run_dir)
    assert {name: len(table) for name, table in tables.items()} == {
        "train": 4, "validation": 2, "test": 6
    }
    assert tables["train"]["prediction_time"].max() < tables["validation"]["prediction_time"].min()
    assert tables["validation"]["prediction_time"].max() < tables["test"]["prediction_time"].min()
    assert all(table["prediction_time"].is_monotonic_increasing for table in tables.values())


@pytest.mark.parametrize(
    ("moment", "partition"),
    [
        ("2025-05-25T00:00:00Z", "train"),
        ("2025-05-26T23:59:59.999999Z", "train"),
        ("2025-05-27T00:00:00Z", "validation"),
        ("2025-05-27T23:59:59.999999Z", "validation"),
        ("2025-05-28T00:00:00Z", "test"),
        ("2025-05-30T23:59:59.999999Z", "test"),
        ("2025-05-26T21:00:00-04:00", "validation"),  # 27 May at 01:00 in UTC.
    ],
)
def test_days_begin_and_end_at_midnight_utc(moment, partition):
    table = joined()
    extra = table.iloc[[0]].assign(
        market_id="999", event_id="999", prediction_time=pd.Timestamp(moment).tz_convert("UTC")
    )
    parts = prep.split_by_time(pd.concat([table, extra], ignore_index=True))
    assert [name for name, part in parts.items() if "999" in set(part["market_id"])] == [partition]


@pytest.mark.parametrize("moment", ["2025-05-16T23:59:59Z", "2025-05-31T00:00:00Z"])
def test_market_outside_every_period_is_refused_not_dropped(moment):
    table = joined()
    table.loc[0, ["event_id", "prediction_time"]] = ["999", pd.Timestamp(moment)]
    with pytest.raises(prep.DatasetError, match="1 markets are outside every period"):
        prep.split_by_time(table)


def test_event_in_two_partitions_is_refused():
    table = joined()
    table.loc[4, "event_id"] = table.loc[3, "event_id"]
    with pytest.raises(prep.DatasetError, match=r"more than one partition: \['11'\]"):
        prep.split_by_time(table)


def test_no_event_is_shared_between_saved_partitions(run_dir):
    events = [set(table["event_id"]) for table in read(run_dir).values()]
    assert sum(map(len, events)) == len(set.union(*events)) == 6


@pytest.mark.parametrize("change", ["one class", "empty"])
def test_partition_needs_both_classes(change):
    table = joined()
    in_test = table["prediction_time"] >= pd.Timestamp("2025-05-28", tz="UTC")
    if change == "one class":
        table.loc[in_test, "target"] = 0
    else:
        table = table[~in_test]
    with pytest.raises(prep.DatasetError, match="test must contain both classes"):
        prep.split_by_time(table)


@pytest.mark.parametrize(
    "splits",
    [
        {"train": ("2025-05-25", "2025-05-27"), "validation": ("2025-05-27", "2025-05-30")},
        {"train": ("2025-05-28", "2025-05-30"), "validation": ("2025-05-25", "2025-05-27")},
        {"train": ("2025-05-30", "2025-05-25")},
    ],
)
def test_overlapping_or_reversed_periods_are_refused(splits):
    with pytest.raises(prep.DatasetError, match="overlap or are out of order"):
        prep.split_by_time(joined(), splits)


def test_prediction_time_without_a_timezone_is_refused():
    table = joined()
    table["prediction_time"] = table["prediction_time"].dt.tz_localize(None)
    with pytest.raises(prep.DatasetError, match="must have a timezone"):
        prep.split_by_time(table)


# --- Output files ---


def test_summary_describes_the_saved_tables(run_dir):
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["rows"] == 12
    assert summary["predictors"] == prep.PREDICTORS
    assert summary["split"]["periods"]["validation"] == ["2025-05-27", "2025-05-27"]
    assert "not a realistic live backtest" in summary["split"]["warning"]
    train = summary["partitions"]["train"]
    assert (train["rows"], train["events"], train["yes"], train["no"]) == (4, 2, 2, 2)
    assert train["yes_share"] == 0.5
    assert train["first_prediction_time"] == "2025-05-25T12:00:00+00:00"
    assert train["last_prediction_time"] == "2025-05-26T12:00:00+00:00"
    assert train["rows_by_prediction_time"] == {
        "2025-05-25T12:00:00+00:00": 2, "2025-05-26T12:00:00+00:00": 2
    }
    assert train["missing_before"]["rolling_mean_7"] == 1
    assert train["missing_before"]["last_price"] == 0
    assert set(train["missing_after"].values()) == {0}


def test_summary_shows_which_results_were_known_when_the_next_partition_begins(inputs):
    labels = make_labels()
    # Validation begins on 27 May at 12:00. One result comes exactly then, one just after.
    labels.loc[0, "closed_time"] = pd.Timestamp("2025-05-27T12:00", tz="UTC")
    labels.loc[1, "closed_time"] = pd.Timestamp("2025-05-27T12:01", tz="UTC")
    inputs.save(make_features(), labels)
    summary = json.loads((inputs.prepare() / "summary.json").read_text(encoding="utf-8"))
    known = summary["label_availability"]
    assert known.keys() == {"train", "validation"}
    assert (known["train"]["markets_closed_by_then"], known["train"]["markets"]) == (1, 4)
    assert known["train"]["next_partition_begins"] == "2025-05-27T12:00:00+00:00"
    assert known["validation"]["markets_closed_by_then"] == 0


def test_manifest_records_inputs_outputs_and_this_module(run_dir, inputs):
    opened, manifest = provenance.open_run(inputs.out)
    assert opened == run_dir
    assert (manifest["features_run"], manifest["price_history_run"]) == ("f1", "p1")
    assert manifest["rows_saved"] == {"train": 4, "validation": 2, "test": 6}
    recorded = manifest["provenance"]
    assert set(recorded["outputs"]) == {path.name for path in run_dir.iterdir()} - {
        "manifest.json"
    }
    module = "app/models/prepare_dataset.py"
    assert recorded["inputs"][module] == provenance.fingerprint(Path(prep.__file__))
    files = {Path(name).name for name in recorded["inputs"]}
    assert files == {
        "features.parquet", "labels.parquet", "manifest.json", "prepare_dataset.py"
    }
    assert len(recorded["inputs"]) == 5  # Two of them are manifests.
    assert recorded["random_seed"] is None
    assert provenance.rebuild_problems(manifest) == []


@pytest.mark.parametrize(
    ("changes", "matches"), [("", True), ("?? app/models/prepare_dataset.py", False)]
)
def test_uncommitted_module_never_counts_as_matching_the_commit(monkeypatch, changes, matches):
    monkeypatch.setattr(provenance, "_git", lambda *arguments: changes)
    recorded = {"inputs": {}, "git": {"commit": "abc", "code_matches_commit": True}}
    prep._record_this_module(recorded)
    assert recorded["git"]["dataset_module_matches_commit"] is matches
    assert recorded["git"]["code_matches_commit"] is matches


def test_changed_output_is_noticed(run_dir, inputs):
    pd.DataFrame({"a": [1]}).to_parquet(run_dir / "test.parquet")
    with pytest.raises(ValueError, match="changed after it was saved.*test.parquet"):
        provenance.open_run(inputs.out)


def test_same_inputs_give_identical_files_and_leave_the_first_run_alone(run_dir, inputs):
    before = {path: path.read_bytes() for path in run_dir.iterdir()}
    again = inputs.prepare()
    assert again != run_dir
    assert {path: path.read_bytes() for path in run_dir.iterdir()} == before
    for name in prep.SPLITS:
        file = f"{name}.parquet"
        assert (again / file).read_bytes() == (run_dir / file).read_bytes()


def test_order_of_the_input_rows_does_not_matter(inputs):
    inputs.save(make_features(), make_labels())
    inputs.save(
        make_features().sample(frac=1, random_state=5), make_labels(), features_run="shuffled"
    )
    first, second = read(inputs.prepare("f1")), read(inputs.prepare("shuffled"))
    for name in prep.SPLITS:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_run_with_an_id_that_exists_is_refused(inputs, monkeypatch):
    inputs.save(make_features(), make_labels())
    monkeypatch.setattr(provenance, "new_run_id", lambda *arguments: "same")
    run_dir = inputs.prepare()
    before = {path: path.read_bytes() for path in run_dir.iterdir()}
    with pytest.raises(FileExistsError):
        inputs.prepare()
    assert {path: path.read_bytes() for path in run_dir.iterdir()} == before


# --- Failures ---


def test_other_price_run_is_refused(inputs):
    inputs.save(make_features(), make_labels())
    with pytest.raises(prep.DatasetError, match="were made from price run p1"):
        inputs.prepare("f1", "p2")


def test_price_run_replaced_since_the_features_were_made_is_refused(inputs):
    inputs.save(make_features(), make_labels())
    Inputs.write_manifest(inputs.folder / "prices" / "p1", "labels.parquet", {"new": True})
    with pytest.raises(prep.DatasetError, match="not the version the features were made from"):
        inputs.prepare()


@pytest.mark.parametrize("changes", [{"complete": False}, {"error": "failed"}])
def test_unfinished_feature_run_is_refused(inputs, changes):
    inputs.save(make_features(), make_labels(), **changes)
    with pytest.raises(ValueError, match="incomplete or failed"):
        inputs.prepare()


def test_changed_labels_file_is_refused(inputs):
    inputs.save(make_features(), make_labels())
    make_labels().iloc[1:].to_parquet(inputs.folder / "prices" / "p1" / "labels.parquet")
    with pytest.raises(ValueError, match="changed after it was saved.*labels.parquet"):
        inputs.prepare()


def test_nothing_is_written_when_a_check_fails(inputs):
    labels = make_labels()
    labels.loc[0, "gamma_resolution_status"] = "disputed"
    inputs.save(make_features(), labels)
    with pytest.raises(prep.DatasetError, match="not resolved"):
        inputs.prepare()
    assert not inputs.out.exists()


def test_final_check_runs_before_anything_is_written(inputs, monkeypatch):
    inputs.save(make_features(), make_labels())
    fill = prep.impute
    monkeypatch.setattr(prep, "impute", lambda *args: fill(*args).assign(rolling_std_7=NAN))
    with pytest.raises(prep.DatasetError, match="missing or infinite"):
        inputs.prepare()
    assert not inputs.out.exists()


def test_interrupted_run_has_no_manifest_and_is_never_used(inputs, monkeypatch):
    inputs.save(make_features(), make_labels())
    save = prep.save_json

    def fail_on_summary(data: Any, path: Path) -> None:
        if path.name == "summary.json":
            raise OSError("disk full")
        save(data, path)

    monkeypatch.setattr(prep, "save_json", fail_on_summary)
    with pytest.raises(OSError, match="disk full"):
        inputs.prepare()
    with pytest.raises(FileNotFoundError, match="no run with a manifest"):
        provenance.open_run(inputs.out)


def test_command_reports_a_failure_clearly(monkeypatch, capsys):
    def fail(*arguments: Any) -> None:
        raise prep.DatasetError("the reason")

    monkeypatch.setattr(prep, "prepare_dataset", fail)
    monkeypatch.setattr("sys.argv", ["prepare_dataset"])
    assert prep.main() == 1
    assert "Preparing the dataset failed: the reason" in capsys.readouterr().out
