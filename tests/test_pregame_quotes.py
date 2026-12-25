"""Replay an uncached ESPN Core response against its actual schedule row."""

import json
from datetime import datetime
from pathlib import Path

import pytest

from cfb_raw_scrape import pregame_quotes as quotes

FIXTURES = Path(__file__).parent / "fixtures"
GAME = 401874417


@pytest.fixture
def capture_pair():
    # Virginia–Northwestern. The game row is a projection of the schedule master
    # at fc07711f6f. The odds are the complete Core collection received Dec 25 UTC.
    return json.loads((FIXTURES / f"pregame_{GAME}.json").read_bytes())


def test_replay_preserves_receipt_and_keeps_the_first_writer(
    capture_pair, tmp_path, monkeypatch
):
    row, receipt = capture_pair["schedule"], capture_pair["receipt"]
    received = datetime.fromisoformat(receipt["observed_at"])
    monkeypatch.setattr(quotes, "_now", lambda: received)
    requested = []

    def fetch(game):
        requested.append(game)
        return receipt["response"]

    monkeypatch.setattr(quotes, "_fetch", fetch)
    path = quotes.capture(GAME, [row], tmp_path)
    assert path.name == f"{GAME}.json"
    assert json.loads(path.read_bytes()) == receipt
    with pytest.raises(FileExistsError):
        quotes.capture(GAME, [row], tmp_path)
    assert requested == [GAME]


def test_write_race_never_replaces_an_existing_receipt(
    capture_pair, tmp_path, monkeypatch
):
    row, receipt = capture_pair["schedule"], capture_pair["receipt"]
    monkeypatch.setattr(
        quotes, "_now", lambda: datetime.fromisoformat(receipt["observed_at"])
    )
    target = tmp_path / f"{GAME}.json"
    first = None

    def competing_write(game):
        nonlocal first
        # Keep the same evidence in a different key order so overwrites are visible.
        quotes.write_json_atomic(dict(reversed(receipt.items())), target)
        first = target.read_bytes()
        return receipt["response"]

    monkeypatch.setattr(quotes, "_fetch", competing_write)
    with pytest.raises(FileExistsError):
        quotes.capture(GAME, [row], tmp_path)
    assert target.read_bytes() == first
    assert list(tmp_path.iterdir()) == [target]


def test_response_received_at_kickoff_cannot_be_banked(
    capture_pair, tmp_path, monkeypatch
):
    row, receipt = capture_pair["schedule"], capture_pair["receipt"]
    times = iter(
        [datetime.fromisoformat(receipt[key]) for key in ("observed_at", "kickoff")]
    )
    monkeypatch.setattr(quotes, "_now", lambda: next(times))
    monkeypatch.setattr(quotes, "_fetch", lambda game: receipt["response"])
    with pytest.raises(ValueError, match="reached kickoff"):
        quotes.capture(GAME, [row], tmp_path)
    assert not list(tmp_path.iterdir())


def test_expired_or_ambiguous_schedule_never_fetches(
    capture_pair, tmp_path, monkeypatch
):
    row, receipt = capture_pair["schedule"], capture_pair["receipt"]
    monkeypatch.setattr(
        quotes, "_now", lambda: datetime.fromisoformat(receipt["kickoff"])
    )
    monkeypatch.setattr(
        quotes, "_fetch", lambda game: pytest.fail("unexpected request")
    )
    for rows in (
        [],
        [row, row],
        [row],
        [dict(row, time_valid=False)],
        [dict(row, start_date=row["date"][:-1])],
    ):
        with pytest.raises(ValueError):
            quotes.capture(GAME, rows, tmp_path)
    assert not list(tmp_path.iterdir())


def test_incomplete_or_unrelated_response_is_rejected(capture_pair):
    response = capture_pair["receipt"]["response"]
    with pytest.raises(ValueError, match="incomplete"):
        quotes._check_response(GAME, dict(response, pageCount=2))
    with pytest.raises(ValueError, match="Unexpected Core game"):
        quotes._check_response(401628455, response)


def test_elapsed_deadline_catches_partial_clock_rollback(
    capture_pair, tmp_path, monkeypatch
):
    row, receipt = capture_pair["schedule"], capture_pair["receipt"]
    received = datetime.fromisoformat(receipt["observed_at"])
    kickoff = datetime.fromisoformat(receipt["kickoff"])
    # The wall clock still reads pregame, but the elapsed time reaches kickoff.
    elapsed = iter([0, round((kickoff - received).total_seconds() * 1_000_000) * 1_000])
    monkeypatch.setattr(quotes, "monotonic_ns", lambda: next(elapsed))
    monkeypatch.setattr(quotes, "_now", lambda: received)
    monkeypatch.setattr(quotes, "_fetch", lambda game: receipt["response"])
    with pytest.raises(ValueError, match="reached kickoff"):
        quotes.capture(GAME, [row], tmp_path)
    assert not list(tmp_path.iterdir())
