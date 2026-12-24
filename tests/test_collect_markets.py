"""Tests for the market collector. They use fake responses, never the network."""

import json
from pathlib import Path
from typing import Any

import pytest
import requests

from app.data import collect_markets as cm

MARKET = {
    "id": "1",
    "question": "Will it rain?",
    "active": True,
    "closed": False,
    "outcomes": '["Yes", "No"]',
    "outcomePrices": '["0.4", "0.6"]',
    "clobTokenIds": '["111", "222"]',
    "volume": "12.5",
    "volumeNum": 12.5,
    "liquidity": "3.5",
    "tags": [{"id": "9", "label": "Weather"}],
    "events": [{"id": "77"}],
    "someFutureField": {"keep": "me"},
}


def make_response(
    body: Any, status: int = 200, headers: dict[str, str] | None = None
) -> requests.Response:
    response = requests.Response()
    response.status_code = status
    response._content = body if isinstance(body, bytes) else json.dumps(body).encode()
    response.headers.update(headers or {})
    return response


class FakeAPI:
    """Replays queued replies, and records the requests and waits."""

    def __init__(self) -> None:
        self.replies: list[requests.Response | Exception] = []
        self.calls: list[dict[str, Any]] = []
        self.sleeps: list[float] = []

    def get(self, session: Any, url: str, params: dict, timeout: Any) -> requests.Response:
        self.calls.append({"url": url, "params": dict(params), "timeout": timeout})
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> FakeAPI:
    fake = FakeAPI()
    monkeypatch.setattr(
        requests.Session, "get", lambda self, url, **kwargs: fake.get(self, url, **kwargs)
    )
    monkeypatch.setattr(cm.time, "sleep", fake.sleeps.append)
    return fake


def collect(tmp_path: Path, **options: Any) -> dict[str, Any]:
    return cm.collect_markets(
        raw_dir=tmp_path / "raw", processed_dir=tmp_path / "processed", **options
    )


def read_only_manifest(tmp_path: Path) -> dict[str, Any]:
    (path,) = (tmp_path / "raw").glob("*/manifest.json")
    return json.loads(path.read_text(encoding="utf-8"))


# --- Fetching and retries ---


def test_request_has_a_timeout(api):
    api.replies = [make_response({"markets": []})]
    cm.fetch_page(requests.Session(), {})
    assert api.calls[0]["timeout"] == cm.TIMEOUT


@pytest.mark.parametrize(
    "failure",
    [
        requests.ConnectionError("offline"),
        requests.Timeout("too slow"),
        make_response({"error": "busy"}, status=503),
        make_response(b"<html>not json</html>"),
    ],
    ids=["connection", "timeout", "http-503", "bad-json"],
)
def test_temporary_failure_is_retried(api, failure):
    api.replies = [failure, make_response({"markets": []})]
    _, payload = cm.fetch_page(requests.Session(), {})
    assert payload == {"markets": []}
    assert api.sleeps == [1.0]


def test_gives_up_after_max_attempts(api):
    api.replies = [requests.ConnectionError("offline")] * cm.MAX_ATTEMPTS
    with pytest.raises(cm.GammaAPIError, match="gave up"):
        cm.fetch_page(requests.Session(), {})
    assert len(api.calls) == cm.MAX_ATTEMPTS
    assert api.sleeps == [1.0, 2.0, 4.0]


def test_client_error_is_not_retried(api):
    api.replies = [make_response({"error": "invalid cursor"}, status=422)]
    with pytest.raises(cm.GammaAPIError, match="422.*invalid cursor"):
        cm.fetch_page(requests.Session(), {})
    assert len(api.calls) == 1


@pytest.mark.parametrize(("header", "wait"), [("7", 7.0), ("9999", 60.0), ("soon", 1.0)])
def test_retry_after_is_respected_within_limits(api, header, wait):
    api.replies = [
        make_response({}, status=429, headers={"Retry-After": header}),
        make_response({"markets": []}),
    ]
    cm.fetch_page(requests.Session(), {})
    assert api.sleeps == [wait]


# --- Validation ---


@pytest.mark.parametrize(
    "payload",
    [[], None, {}, {"markets": None}, {"markets": {}}, {"markets": [], "next_cursor": 5}],
)
def test_invalid_page_structure_is_rejected(payload):
    with pytest.raises(cm.GammaAPIError):
        cm.validate_page(payload)


# --- Extraction ---


def test_extracts_and_decodes_fields():
    record = cm.extract_market(MARKET)
    assert record["market_id"] == "1"
    assert record["question"] == "Will it rain?"
    assert record["active"] is True
    assert record["closed"] is False
    assert record["outcomes"] == ["Yes", "No"]
    assert record["token_ids"] == ["111", "222"]
    assert record["volume"] == 12.5
    assert record["liquidity"] == 3.5  # From text, because liquidityNum is absent.
    assert record["tags"] == ["Weather"]
    assert record["event_ids"] == ["77"]
    assert record["unreadable_fields"] == []


def test_missing_fields_become_none_and_are_not_invented():
    record = cm.extract_market({"id": "1"})
    assert record.pop("market_id") == "1"
    assert record.pop("unreadable_fields") == []
    assert set(record.values()) == {None}


def test_zero_is_kept_as_a_real_value():
    record = cm.extract_market({"id": "1", "volumeNum": 0, "liquidity": "0"})
    assert record["volume"] == 0
    assert record["liquidity"] == 0


def test_unreadable_values_are_reported():
    record = cm.extract_market(
        {"id": "1", "outcomes": "[broken", "clobTokenIds": '"text"', "volume": "NaN"}
    )
    assert record["outcomes"] is None
    assert record["token_ids"] is None
    assert record["volume"] is None
    assert record["unreadable_fields"] == ["outcomes", "clobTokenIds", "volume"]


@pytest.mark.parametrize("market", [None, "text", {}, {"id": None}, {"id": ""}])
def test_market_without_an_id_is_invalid(market):
    with pytest.raises(ValueError):
        cm.extract_market(market)


# --- Whole runs ---


def test_follows_cursor_and_saves_everything(api, tmp_path):
    first = make_response({"markets": [MARKET], "next_cursor": "abc"})
    second = make_response({"markets": [{"id": "2"}]})
    api.replies = [first, second]

    manifest = collect(tmp_path, max_pages=None)

    assert "after_cursor" not in api.calls[0]["params"]
    assert api.calls[1]["params"]["after_cursor"] == "abc"
    assert manifest["complete"] is True
    assert manifest["markets_extracted"] == 2

    run_dir = tmp_path / "raw" / manifest["run_id"]
    assert (run_dir / "page_0001.json").read_bytes() == first.content
    assert (run_dir / "page_0002.json").read_bytes() == second.content
    assert b"someFutureField" in (run_dir / "page_0001.json").read_bytes()

    processed = tmp_path / "processed" / f"{manifest['run_id']}.json"
    records = json.loads(processed.read_text(encoding="utf-8"))
    assert [record["market_id"] for record in records] == ["1", "2"]


def test_max_pages_stops_early_and_is_marked_incomplete(api, tmp_path):
    api.replies = [make_response({"markets": [MARKET], "next_cursor": "abc"})]
    manifest = collect(tmp_path, max_pages=1)
    assert len(api.calls) == 1
    assert manifest["complete"] is False


def test_closed_filter_is_sent_as_lowercase_text(api, tmp_path):
    api.replies = [make_response({"markets": []})]
    collect(tmp_path, closed=True)
    assert api.calls[0]["params"]["closed"] == "true"


def test_repeated_cursor_does_not_loop_forever(api, tmp_path):
    page = {"markets": [MARKET], "next_cursor": "same"}
    api.replies = [make_response(page), make_response(page)]
    with pytest.raises(cm.GammaAPIError, match="repeated a cursor"):
        collect(tmp_path, max_pages=None)


def test_bad_market_is_rejected_without_losing_the_others(api, tmp_path):
    api.replies = [make_response({"markets": [{"question": "no id"}, MARKET]})]
    manifest = collect(tmp_path)
    assert manifest["markets_extracted"] == 1
    assert manifest["rejected"] == [
        {"page": 1, "position": 0, "reason": "market has no usable 'id'"}
    ]


def test_failure_part_way_keeps_pages_and_records_the_error(api, tmp_path):
    api.replies = [
        make_response({"markets": [MARKET], "next_cursor": "abc"}),
        make_response({"error": "bad request"}, status=422),
    ]
    with pytest.raises(cm.GammaAPIError):
        collect(tmp_path, max_pages=None)

    manifest = read_only_manifest(tmp_path)
    assert manifest["complete"] is False
    assert "422" in manifest["error"]
    assert len(list((tmp_path / "raw").glob("*/page_*.json"))) == 1
    assert not (tmp_path / "processed").exists()


def test_page_with_wrong_structure_is_still_saved(api, tmp_path):
    api.replies = [make_response({"unexpected": True})]
    with pytest.raises(cm.GammaAPIError, match="markets"):
        collect(tmp_path)
    (page,) = (tmp_path / "raw").glob("*/page_*.json")
    assert json.loads(page.read_bytes()) == {"unexpected": True}


@pytest.mark.parametrize("options", [{"limit": 0}, {"limit": 101}, {"max_pages": 0}])
def test_invalid_options_are_refused(tmp_path, options):
    with pytest.raises(ValueError):
        collect(tmp_path, **options)
