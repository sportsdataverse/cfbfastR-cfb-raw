"""Collect a single pregame ESPN Core response for local CFB line validation.

From python/, run python -m cfb_raw_scrape.pregame_quotes GAME_ID --schedule
../cfb/cfb_schedule_master.parquet --out DIR. Choose a fresh output directory
for a new observation. This command never publishes or changes processor inputs.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic_ns
from urllib.parse import urlsplit

from ._cfb_raw_utils import write_json_atomic


def _time(value: str) -> datetime:
    if (
        not isinstance(value, str)
        or (parsed := datetime.fromisoformat(value)).tzinfo is None
    ):
        raise ValueError("Expected a timezone-aware scheduled kickoff")
    return parsed.astimezone(UTC)


def _kickoff(game: int, rows: list[dict]) -> datetime:
    if len(rows) != 1 or rows[0]["game_id"] != game or rows[0]["id"] != str(game):
        raise ValueError(f"Expected one matching schedule row for {game}")
    row = rows[0]
    if (
        row["status_type_state"] != "pre"
        or row["status_type_name"] != "STATUS_SCHEDULED"
        or row["time_valid"] is not True
        or row["date_valid"] is not True
    ):
        raise ValueError(f"No confirmed upcoming kickoff for {game}")
    start = _time(row["start_date"])
    if _time(row["date"]) != start:
        raise ValueError(f"Conflicting schedule dates for {game}")
    return start


def _check_response(game: int, response: dict) -> None:
    items = response.get("items") if isinstance(response, dict) else None
    if (
        not isinstance(items, list)
        or not items
        or any(
            type(response.get(key)) is not int
            for key in ("count", "pageIndex", "pageCount")
        )
        or len(items) != response.get("count")
        or response.get("pageIndex") != 1
        or response.get("pageCount") != 1
    ):
        raise ValueError(f"Missing or incomplete Core odds for {game}")
    base = f"/v2/sports/football/leagues/college-football/events/{game}/competitions/{game}/odds"
    for item in items:
        provider = item.get("provider") if isinstance(item, dict) else None
        book = str(provider.get("id")) if isinstance(provider, dict) else ""
        ref = urlsplit(str(item.get("$ref"))) if isinstance(item, dict) else None
        if (
            not book.isascii()
            or not book.isdecimal()
            or ref is None
            or ref.scheme not in {"http", "https"}
            or ref.hostname != "sports.core.api.espn.com"
            or ref.path != f"{base}/{book}"
        ):
            raise ValueError(f"Unexpected Core game or book for {game}")
    # The shared JSON writer normalizes non-finite floats. Reject them before
    # writing so evidence always preserves the actual provider response.
    json.dumps(response, allow_nan=False)


def _fetch(game: int) -> dict:
    from sportsdataverse.cfb import espn_cfb_game_odds

    return espn_cfb_game_odds(
        event_id=game,
        return_parsed=False,
        params={"limit": 100},
        cache_ttl=0,
        num_retries=0,
    )


def _now() -> datetime:
    return datetime.now(UTC)


def capture(game: int, rows: list[dict], directory: Path) -> Path:
    """Timestamp receipt of the exact response. Never date an older archive by its file time."""
    kickoff = _kickoff(game, rows)
    target = directory / f"{game}.json"
    if target.exists():
        raise FileExistsError(target)
    clock_start = monotonic_ns()
    started = _now()
    if started >= kickoff:
        raise ValueError(f"Already at or past kickoff for {game}")
    # A partial wall-clock rollback can still leave received after started.
    remaining_us = (kickoff - started) // timedelta(microseconds=1)
    deadline = clock_start + remaining_us * 1_000
    response = _fetch(game)
    received = _now()
    if not started <= received < kickoff or monotonic_ns() >= deadline:
        raise ValueError(
            f"Clock moved backwards or response reached kickoff for {game}"
        )
    _check_response(game, response)
    record = {
        "response": response,
        "observed_at": received.isoformat(),
        "kickoff": kickoff.isoformat(),
    }
    directory.mkdir(parents=True, exist_ok=True)
    # A second writer may have arrived during the request. Link a complete
    # file without replacement, so readers never see a partial receipt.
    with TemporaryDirectory(dir=directory) as tmp:
        staged = Path(tmp) / target.name
        write_json_atomic(record, staged)
        os.link(staged, target)
    return target


def main() -> None:
    import polars as pl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", type=int)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = (
        pl.scan_parquet(args.schedule)
        .filter(pl.col("game_id") == args.game)
        .collect()
        .to_dicts()
    )
    print(capture(args.game, rows, args.out))


if __name__ == "__main__":
    main()
