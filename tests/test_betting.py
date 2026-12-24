import importlib.util
from pathlib import Path

P = Path(__file__).parents[1] / "python" / "cfb_raw_scrape" / "cfb_betting.py"
spec = importlib.util.spec_from_file_location("cfb_betting", P)
b = importlib.util.module_from_spec(spec)
spec.loader.exec_module(b)


class _Proc:
    gameSpread = -7.5
    overUnder = 52.5
    homeFavorite = True
    gameSpreadAvailable = True
    overUnderAvailable = True
    odds_source = "summary_pickcenter"


def test_capture_betting_stable_shape():
    raw = {"pickcenter": [{"spread": -7.5}], "odds": [], "predictor": {},
           "againstTheSpread": []}
    out = b.capture_betting(raw, _Proc(), odds_full=[{"provider": "x"}], propbets=[])
    assert out["game_spread"] == -7.5
    assert out["over_under"] == 52.5
    assert out["home_favorite"] is True
    assert out["home_team_spread"] == -7.5  # favorite -> -abs(spread)
    assert out["game_spread_available"] is True
    assert out["over_under_available"] is True
    assert out["odds_source"] == "summary_pickcenter"
    for k in ("pickcenter", "odds", "predictor", "against_the_spread",
              "odds_core_items", "odds_full", "propbets"):
        assert k in out


def test_capture_betting_handles_missing_keys():
    out = b.capture_betting({}, _Proc(), odds_full=None, propbets=None)
    assert out["pickcenter"] == [] and out["odds"] == [] and out["propbets"] == []
    assert out["predictor"] == {}


def test_home_team_spread_sign_when_away_favorite():
    class _AwayFav(_Proc):
        homeFavorite = False
    out = b.capture_betting({}, _AwayFav(), odds_full=None, propbets=None)
    assert out["home_team_spread"] == 7.5  # away favorite -> +abs(spread)


def test_odds_override_from_betting_roundtrip():
    betting = {"game_spread": -10.5, "over_under": 60.0, "home_favorite": True,
               "game_spread_available": True}
    o = b.odds_override_from_betting(betting)
    assert o == {"gameSpread": -10.5, "overUnder": 60.0, "homeFavorite": True,
                 "gameSpreadAvailable": True, "overUnderAvailable": True}


# ACC-2026-0112: the override always carries overUnderAvailable, so the rebuilt plays are never null.
# The shapes are those of real banked auxes (cfb/betting/json): 401628455 carries ESPN BET's 55.5 in
# odds_full.items; 322590152 a 51.0 core-odds total with no items banked; most pre-2014 auxes the
# processor's 55.5 default and no raw odds at all.
_BET = {"game_spread": -48.5, "home_favorite": True, "game_spread_available": True}


def test_a_banked_market_55_5_total_is_available():
    full = {"items": [{"provider": {"name": "ESPN BET"}, "spread": -48.5, "overUnder": 55.5}]}
    o = b.odds_override_from_betting({**_BET, "over_under": 55.5, "odds_full": full})
    assert o["overUnderAvailable"] is True


def test_a_non_default_total_without_raw_odds_is_available():
    assert b.over_under_available({**_BET, "over_under": 51.0, "odds_core_items": []}) is True


def test_the_default_total_without_raw_odds_is_not():
    assert b.odds_override_from_betting({**_BET, "over_under": 55.5})["overUnderAvailable"] is False
    assert b.over_under_available({**_BET, "over_under": 55.0}) is False  # the old pickcenter default


def test_a_missing_total_is_filled_and_flagged():
    o = b.odds_override_from_betting({**_BET, "over_under": None, "over_under_available": True})
    assert o["overUnder"] == 55.5 and o["overUnderAvailable"] is False


def test_the_persisted_flag_wins():
    assert b.over_under_available({**_BET, "over_under": 51.0, "over_under_available": False}) is False
    assert b.over_under_available({**_BET, "over_under": 51.0, "over_under_available": "false"}) is False
    assert b.over_under_available({**_BET, "over_under": 55.5, "over_under_available": 1}) is True
    # None (a processor that did not know) falls through to the raw payloads / the total
    assert b.over_under_available({**_BET, "over_under": 51.0, "over_under_available": None}) is True


def test_a_stringified_total_is_read():
    """322430041's aux stores its total as "[47.]" (8,306 banked auxes do)."""
    assert b.over_under_available({**_BET, "over_under": "[47.]"}) is True
    assert b.over_under_available({**_BET, "over_under": "[55.5]"}) is False


def test_capture_betting_keeps_an_unknown_flag_unknown():
    class _Unknown(_Proc):
        overUnderAvailable = None
    assert b.capture_betting({}, _Unknown())["over_under_available"] is None


def test_capture_betting_persists_a_defaulted_total():
    class _NoTotal(_Proc):
        overUnder = 55.5
        overUnderAvailable = False
    assert b.capture_betting({}, _NoTotal())["over_under_available"] is False


def test_odds_override_from_betting_none_when_incomplete():
    assert b.odds_override_from_betting({}) is None
    assert b.odds_override_from_betting({"over_under": 50}) is None  # no game_spread

def test_captured_core_quote_keeps_the_selected_market():
    # Processor scalars replayed from cfbfastR-cfb-data final_401628455.json,
    # betting.odds_full, using sportsdataverse-py beda69f59ba.
    from types import SimpleNamespace

    proc = SimpleNamespace(
        gameSpread=-48.5, homeFavorite=True, overUnder=55.5, gameSpreadAvailable=True,
        overUnderAvailable=True, odds_source="core_odds_api",
        odds_provider="ESPN BET", odds_line_type="close",
    )
    captured = b.capture_betting({}, proc)
    assert (captured["odds_provider"], captured["odds_line_type"]) == ("ESPN BET", "close")
    assert captured["game_spread"] == -48.5
    # A later fetch must not label a pickcenter quote with the core book.
    proc.odds_source = "summary_pickcenter"
    fallback = b.capture_betting({}, proc)
    assert fallback["odds_provider"] is fallback["odds_line_type"] is None
    # Older processors lack both fields, even on the core path.
    old = _Proc()
    old.odds_source = "core_odds_api"
    legacy = b.capture_betting({}, old)
    assert legacy["odds_provider"] is legacy["odds_line_type"] is None
