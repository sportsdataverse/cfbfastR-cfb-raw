import importlib.util
import json
import sys
from pathlib import Path

P = Path(__file__).parents[1] / "python" / "espn_cfb_60_reprocess.py"
spec = importlib.util.spec_from_file_location("espn_cfb_60_reprocess", P)
rp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rp)
sys.modules.setdefault("espn_cfb_60_reprocess", rp)


class _FakeProc:
    def __init__(self, gameId=0, path_to_json=None, odds_override=None, **kw):
        self.gameId = gameId
        self.odds_override = odds_override
        self.odds_source = "injected"
        self.gameSpread = odds_override["gameSpread"] if odds_override else -7.5
        self.overUnder = odds_override["overUnder"] if odds_override else 52.5
        self.homeFavorite = True
        self.gameSpreadAvailable = True

    def cfb_pbp_disk(self):
        return {}

    def run_processing_pipeline(self):
        return {"plays": [{"id": 1}], "drives": {}, "advBoxScore": {}, "header": {}, "week": 1}


def _seed(base: Path):
    (base / "cfb/json/raw").mkdir(parents=True)
    (base / "cfb/json/raw/401.json").write_text(json.dumps(
        {"header": {"competitions": [{"competitors": [
            {"team": {"id": "333"}, "homeAway": "home"},
            {"team": {"id": "99"}, "homeAway": "away"}]}]}, "injuries": []}))
    for ds, payload in {
        "betting": {"game_spread": -10.5, "over_under": 60.0, "home_favorite": True,
                    "game_spread_available": True, "game_id": 401, "season": 2024},
        "game_rosters": {"game_id": 401, "season": 2024, "data": [{"athlete_id": 5}]},
        "play_participants": {"game_id": 401, "season": 2024, "data": [{"play_id": 1}]},
        "power_index": {"game_id": 401, "season": 2024, "fpi": 1},
        "team_box_extra": {"game_id": 401, "season": 2024},
    }.items():
        d = base / f"cfb/{ds}/json"
        d.mkdir(parents=True)
        (d / "401.json").write_text(json.dumps(payload))


def test_reprocess_offline_injects_odds(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    monkeypatch.setattr(rp, "CFBPlayProcess", _FakeProc)
    rp.reprocess_game(401, season=2024, force=True)
    final = json.loads((tmp_path / "cfb/json/final/401.json").read_text())
    assert final["betting"]["game_spread"] == -10.5     # injected from disk betting
    assert final["game_rosters"] == [{"athlete_id": 5}]
    assert final["processing_version"]


def test_version_gate_skips_current(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    monkeypatch.setattr(rp, "CFBPlayProcess", _FakeProc)
    (tmp_path / "cfb/json/final").mkdir(parents=True)
    (tmp_path / "cfb/json/final/401.json").write_text(json.dumps(
        {"processing_version": rp.PROCESSING_VERSION}))
    assert rp.reprocess_game(401, season=2024, force=False) == "skipped"


def test_pregame_raw_is_not_banked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    _seed(tmp_path)
    raw_path = tmp_path / "cfb/json/raw/401.json"
    raw = json.loads(raw_path.read_text())
    raw["header"]["competitions"][0]["status"] = {"type": {"state": "pre"}}
    rp.write_json_atomic(raw, str(raw_path))
    monkeypatch.setattr(rp, "CFBPlayProcess", _FakeProc)
    assert rp.reprocess_game(401, season=2026, force=True) == "pregame"
    assert not (tmp_path / "cfb/json/final/401.json").exists()


def test_the_committed_consensus_says_whether_each_total_is_a_market_one(monkeypatch):
    """ACC-2026-0112: every consensus override carries overUnderAvailable; False exactly on the 55.5 fill."""
    monkeypatch.chdir(Path(__file__).parents[1])
    rp._consensus_map.cache_clear()
    try:
        m = rp._consensus_map()
    finally:
        rp._consensus_map.cache_clear()
    assert len(m) > 10_000
    assert all(isinstance(o["overUnderAvailable"], bool) for o in m.values())
    filled = [o for o in m.values() if not o["overUnderAvailable"]]
    assert filled and all(o["overUnder"] == 55.5 for o in filled)
    # a market total of exactly 55.5 is kept as one (the processor's own fallback would call it default)
    assert any(o["overUnderAvailable"] and o["overUnder"] == 55.5 for o in m.values())


def test_a_consensus_built_before_the_flag_resolves_it_from_the_total(tmp_path, monkeypatch):
    """An older consensus has no column: the flag is never left out (an older sdv-py publishes it null)."""
    import polars as pl

    monkeypatch.chdir(tmp_path)
    (tmp_path / "cfb").mkdir()
    full = pl.read_parquet(Path(__file__).parents[1] / "cfb/odds_consensus.parquet")
    sample = pl.concat([
        full.filter(~pl.col("overUnderAvailable")).head(2),          # filled 55.5
        full.filter(pl.col("overUnderAvailable") & (pl.col("overUnder") != 55.5)).head(2),
    ])
    sample.drop("overUnderAvailable").write_parquet(tmp_path / "cfb/odds_consensus.parquet")
    rp._consensus_map.cache_clear()
    try:
        m = rp._consensus_map()
    finally:
        rp._consensus_map.cache_clear()
    got = {gid: o["overUnderAvailable"] for gid, o in m.items()}
    assert got == dict(zip(sample["game_id"].to_list(), sample["overUnderAvailable"].to_list()))
