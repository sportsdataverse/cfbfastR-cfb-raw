"""Normalize ESPN betting payloads into a stable, null-safe shape."""
from __future__ import annotations


def capture_betting(raw: dict, proc, *, odds_full=None, propbets=None) -> dict:
    source = getattr(proc, "odds_source", None)
    spread = proc.gameSpread
    home_fav = bool(proc.homeFavorite)
    home_team_spread = -abs(spread) if home_fav else abs(spread)
    return {
        # resolved odds (EPA/WPA inputs) — persisted so reprocess injects them
        "game_spread": spread,
        "over_under": proc.overUnder,
        "home_favorite": home_fav,
        "home_team_spread": home_team_spread,
        "game_spread_available": bool(proc.gameSpreadAvailable),
        # True only for a market total (ACC-2026-0112). Kept None when the processor did not know
        # (an sdv-py before the flag resolved), so over_under_available() reads the raw payloads.
        "over_under_available": getattr(proc, "overUnderAvailable", None),
        "odds_source": source,
        # Only core quotes resolve to a single named book and period. Do not
        # infer provenance from odds_full (a separate, later HTTP request).
        "odds_provider": getattr(proc, "odds_provider", None) if source == "core_odds_api" else None,
        "odds_line_type": getattr(proc, "odds_line_type", None) if source == "core_odds_api" else None,
        # raw payloads for forensics + re-normalization
        "pickcenter": raw.get("pickcenter") or [],
        "odds": raw.get("odds") or [],
        "predictor": raw.get("predictor") or {},
        "against_the_spread": raw.get("againstTheSpread") or [],
        "odds_core_items": raw.get("odds_core_items") or [],
        "odds_full": odds_full or [],
        "propbets": propbets or [],
    }


def _odds_scalar(v):
    """Coerce a persisted odds value to a float scalar (or None).

    Historical betting aux (≈2012-2022) persisted ``game_spread`` / ``over_under``
    as stringified single-element arrays (e.g. ``'[3.]'``, ``'[-7.5]'``,
    ``'[61.5]'``) or as JSON lists; coerce those to a plain float so the
    ``CFBPlayProcess(odds_override=...)`` ``float()`` coercion in ``__init__``
    can't ``ValueError``. Returns None when missing or unparseable.
    """
    if v is None or isinstance(v, bool):  # bool is an int subclass — never a spread
        return None
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, (list, tuple)):
        return _odds_scalar(v[0]) if v else None
    if isinstance(v, str):
        s = v.strip().strip("[]").split(",")[0].strip()
        try:
            return float(s) if s else None
        except ValueError:
            return None
    return None


def over_under_available(betting: dict) -> bool:
    """True only when the persisted betting aux saw a market total (ACC-2026-0112).

    ``capture_betting`` persists ``over_under_available``; an aux banked before that key is
    read off the raw odds payloads it keeps: a non-null ``overUnder`` on a ``pickcenter`` /
    ``odds`` provider or a core-odds item (``odds_core_items``, ``odds_full.items``).
    Without one, a total other than a processor default (55.5; 55.0 on the pickcenter path
    before sdv-py R828-3) still came from a market: the core odds endpoint's items were not
    always banked. A missing total is never a market one. cfbfastR-cfb-data's
    ``reshape_betting`` reads the same way.
    """
    total = _odds_scalar(betting.get("over_under"))
    if total is None:
        return False
    flag = _flag(betting.get("over_under_available"))
    if flag is not None:
        return flag
    full = betting.get("odds_full")
    items = [
        *(betting.get("pickcenter") or []),
        *(betting.get("odds") or []),
        *(betting.get("odds_core_items") or []),
        *((full.get("items") or []) if isinstance(full, dict) else (full or [])),
    ]
    return total not in _DEFAULT_TOTALS or any(
        isinstance(i, dict) and _odds_scalar(i.get("overUnder")) is not None for i in items
    )


#: The totals the processor has filled in when no market had one.
_DEFAULT_TOTALS = (55.5, 55.0)

def _flag(v):
    """A persisted flag: a bool, a number (non-zero), or "true"/"t"/"false"/"f"; else None.

    Reads as cfbfastR-cfb-data's ``_bool`` and the R reshaper's ``.odds_flag``.
    """
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return v != 0
    return {"true": True, "t": True, "false": False, "f": False}.get(str(v).strip().lower())


def odds_override_from_betting(betting: dict):
    """Reconstruct CFBPlayProcess odds_override from a persisted betting dict.
    Returns None if the betting dict is missing the resolved spread (caller then lets
    CFBPlayProcess resolve normally). ``overUnderAvailable`` is always passed, so the
    rebuilt plays never carry a null flag."""
    if not betting or betting.get("game_spread") is None:
        return None
    spread = _odds_scalar(betting.get("game_spread"))
    if spread is None:  # present but unparseable -> let CFBPlayProcess resolve normally
        return None
    over_under = _odds_scalar(betting.get("over_under"))
    if over_under is None:
        over_under = 55.5  # CFBPlayProcess default; the spread is the key EPA/WPA input
    return {
        "gameSpread": spread,
        "overUnder": over_under,
        "homeFavorite": bool(betting.get("home_favorite")),
        "gameSpreadAvailable": bool(betting.get("game_spread_available", False)),
        "overUnderAvailable": over_under_available(betting),
    }
