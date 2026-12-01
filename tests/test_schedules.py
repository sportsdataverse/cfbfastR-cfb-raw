import copy
import json
import shutil
from pathlib import Path

import pandas as pd
import pytest

from cfb_raw_scrape import scrape_cfb_schedules as s


def test_merge_master_dedupes_on_game_id(tmp_path):
    master = tmp_path / "cfb_schedule_master.parquet"
    pd.DataFrame({"game_id": [1, 2], "season": [2004, 2004]}).to_parquet(master)
    new = pd.DataFrame({"game_id": [2, 3], "season": [2004, 2004]})
    s.merge_master(new, str(master))
    out = pd.read_parquet(master).sort_values("game_id")
    assert out["game_id"].tolist() == [1, 2, 3]  # game_id 2 not duplicated


def test_merge_master_takes_int_ids_onto_string_master(tmp_path):
    # sdv-py's schedule ids went Int64 while the master holds strings: the mixed
    # column made every merge_master write fail (2026-10-31 .. 11-01)
    master = tmp_path / "cfb_schedule_master.parquet"
    pd.DataFrame({"game_id": pd.array([1], "int32"), "id": ["1"], "venue_id": ["9"]}).to_parquet(master)
    new = pd.DataFrame(
        {"game_id": pd.array([2], "Int64"), "id": pd.array([2], "Int64"), "venue_id": pd.array([None], "Int64")}
    )
    s.merge_master(s.conform_to_master(new, str(master)), str(master))
    out = pd.read_parquet(master).sort_values("game_id")
    assert out["id"].tolist() == ["1", "2"]
    assert out["venue_id"].isna().tolist() == [False, True]  # null stays null, not "<NA>"


FIXTURES = Path(__file__).parent / "fixtures"


def test_refresh_placeholders_fills_played_fcs_first_round(tmp_path, monkeypatch):
    # real master rows for the 2026 FCS Championship first round (401934095-102):
    # TBD (-1 vs -2) 0-0 slots the FBS scoreboard stopped listing once filled.
    # The events are ESPN's scoreboard/{game_id} responses recorded 2026-12-01.
    master = tmp_path / "cfb_schedule_master.parquet"
    shutil.copy(FIXTURES / "cfb_schedule_master_fcs_r1_2026_placeholders.parquet", master)
    events = json.loads((FIXTURES / "cfb_scoreboard_events_fcs_r1_2026.json").read_text())
    fetched = []

    class Resp:
        def __init__(self, payload):
            self.payload = payload

        def json(self):
            return copy.deepcopy(self.payload)  # the parser mutates the event

    def fake_download(url, **kwargs):
        game_id = int(url.rsplit("/", 1)[1])
        fetched.append(game_id)
        if game_id == 401934101:  # download() raises on a 404; it must cost only this game
            raise RuntimeError("404 Not Found")
        payload = copy.deepcopy(events[str(game_id)])
        if game_id == 401934100:  # no attendance: the int64 cast fails, for this game only
            del payload["competitions"][0]["attendance"]
        if game_id == 401934099:  # ESPN answers with another game: never merged under a new id
            payload["id"] = payload["competitions"][0]["id"] = "401999999"
        return Resp(payload)

    # patch the network at sdv-py's download, so fetch_event's own error handling runs
    monkeypatch.setattr("sportsdataverse.dl_utils.download", fake_download)
    # 401934102 is still listed by the season scrape, so it must not be refetched
    fresh = pd.DataFrame({"game_id": pd.array([401934102], "int32")})
    refreshed = s.refresh_placeholders(fresh, 2026, str(master))
    assert sorted(fetched) == list(range(401934095, 401934102))

    s.merge_master(refreshed, str(master))
    out = pd.read_parquet(master).set_index("game_id")
    assert len(out) == 8 and out.index.dtype == "int32"
    done = out.drop(index=[401934099, 401934100, 401934101, 401934102])
    assert len(done) == 4
    assert not done[["home_id", "away_id"]].isin(s.PLACEHOLDER_TEAM_IDS).any().any()
    assert done["status_type_completed"].all()
    harv = out.loc[401934095]
    assert (harv["home_id"], harv["home_location"], harv["home_score"]) == ("2405", "Monmouth", "34")
    assert (harv["away_id"], harv["away_location"], harv["away_score"]) == ("108", "Harvard", "41")
    assert out.loc[401934101, "home_id"] == "-1"  # its refetch failed: left for the next run
    assert out.loc[401934100, "home_id"] == "-1"  # its cast failed: left for the next run
    assert out.loc[401934099, "home_id"] == "-1"  # the mismatched event was dropped
    assert out.loc[401934102, "home_id"] == "-1"  # untouched: the season scrape owns it


def test_refresh_placeholders_skips_filled_and_other_season_rows(tmp_path, monkeypatch):
    # game 1 has real teams; game 2 is a placeholder from another season
    master = tmp_path / "cfb_schedule_master.parquet"
    pd.DataFrame(
        {
            "game_id": pd.array([1, 2], "int32"),
            "season": pd.array([2026, 2025], "int32"),
            "home_id": ["5", "-1"],
            "away_id": ["6", None],
        }
    ).to_parquet(master)
    monkeypatch.setattr(s, "fetch_event", lambda g, season: pytest.fail(f"game {g} was refetched"))
    assert len(s.refresh_placeholders(pd.DataFrame(), 2026, str(master))) == 0
