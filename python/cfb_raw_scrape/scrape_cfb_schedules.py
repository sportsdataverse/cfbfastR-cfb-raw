"""Scrape CFB schedules per season -> cfb/schedules + master."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import argparse
import logging
from pathlib import Path

import pandas as pd
import sportsdataverse as sdv

from cfb_raw_scrape._cfb_raw_utils import get_logger, most_recent_cfb_season

SCHED_DIR = Path("cfb/schedules")
MASTER = "cfb/cfb_schedule_master.parquet"
#: One game in scoreboard shape -- the same event dict the season scoreboard lists,
#: so sdv-py's own parser turns it into a schedule row. Group-agnostic: it answers
#: for an FCS game that the FBS-group (80) weekly scoreboard no longer lists.
EVENT_URL = "https://site.api.espn.com/apis/site/v2/sports/football/college-football/scoreboard/{game_id}"
#: ESPN's bracket-slot team ids (home -1, away -2, name "TBD") before a slot fills.
PLACEHOLDER_TEAM_IDS = ("-1", "-2")


def fetch_season(season: int) -> pd.DataFrame:
    """Build a complete season schedule by iterating every (season_type, week)
    the ESPN calendar defines and accumulating, deduped on ``game_id``.

    A single ``dates=<year>`` scoreboard query is unreliable: it truncates at the
    API limit (~500, so a ~850-game season loses half) and mis-stamps
    season_type/week on the overflow rows. Fetching each calendar week with an
    explicit ``week`` + ``season_type`` returns correctly-attributed games and
    the whole regular season + postseason.
    """
    try:
        cal = sdv.cfb.espn_cfb_calendar(season=season, return_as_pandas=True)
        week_specs = [
            (int(r["season_type"]), int(r["week"])) for _, r in cal.iterrows()
        ]
    except Exception:
        # Calendar unavailable (rare, very old seasons): regular weeks 1-16 + bowls.
        week_specs = [(2, w) for w in range(1, 17)] + [(3, 1)]

    frames = []
    for season_type, week in week_specs:
        df = sdv.cfb.espn_cfb_schedule(
            dates=season, week=week, season_type=season_type, return_as_pandas=True
        )
        if df is not None and len(df) > 0:
            frames.append(df)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["game_id"], keep="last"
    )
    if "season" not in out.columns:
        out["season"] = season
    return out


def conform_to_master(df: pd.DataFrame, master_path: str = MASTER) -> pd.DataFrame:
    """Cast ``df`` to the master's column dtypes (string ids, int32 game_id).

    sdv-py's schedule frame moved its ids to Int64 (pin 8c46936ea7, 2026-10-29); the
    master and every season file hold them as strings, and the mixed column made
    every ``merge_master`` write fail from 2026-10-31. One dtype per id, fixed here.
    """
    p = Path(master_path)
    if not p.exists():
        return df
    master = pd.read_parquet(p)
    return df.astype({c: master[c].dtype for c in df.columns if c in master.columns})


def merge_master(new: pd.DataFrame, master_path: str = MASTER) -> None:
    p = Path(master_path)
    if p.exists():
        old = pd.read_parquet(p)
        combined = pd.concat([old, new], ignore_index=True)
    else:
        combined = new
    combined = combined.drop_duplicates(subset=["game_id"], keep="last")
    p.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(p, index=False)


def _log(season: int) -> logging.Logger:
    # the logger main() configures for this season (file + stream)
    return logging.getLogger(f"cfb_schedules_{season}")


def fetch_event(game_id: int, season: int) -> dict:
    """One game's scoreboard event, or ``{}`` when ESPN has none.

    ``download`` raises on a 404 (a bracket slot ESPN dropped stays a placeholder
    and is retried every run), so the error is caught here: one dead game must not
    cost every other game's refresh. Retries are capped well below ``download``'s
    defaults (15 x 30s): the refresh is best-effort and runs again next time, so an
    ESPN outage must not stall the scrape job for hours.
    """
    from sportsdataverse.dl_utils import download

    try:
        return download(url=EVENT_URL.format(game_id=game_id), num_retries=2, timeout=15).json()
    except Exception as exc:
        _log(season).warning("refetch of game %s failed: %r", game_id, exc)
        return {}


def refresh_placeholders(fresh: pd.DataFrame, season: int, master_path: str = MASTER) -> pd.DataFrame:
    """Refetch, one game at a time, this season's master rows that still hold a
    bracket placeholder (team id -1/-2 or null) and that ``fresh`` did not list.

    Playoff slots (the FCS Championship rounds) enter the master as TBD-vs-TBD from
    the FBS-group weekly scoreboard ``fetch_season`` reads. Once ESPN fills a slot
    with FCS teams the game leaves that scoreboard, so ``merge_master`` (keep=last)
    never overwrites the TBD row and the played game stays 0-0 forever. Only those
    rows are refetched: adding whole FCS weeks would put them in front of the pbp
    reprocess, which enumerates its games from the master.

    Returns the refetched rows conformed to the master dtypes (zero rows if none).
    """
    p = Path(master_path)
    if not p.exists():
        return fresh.iloc[0:0]
    m = pd.read_parquet(p, columns=["game_id", "season", "home_id", "away_id"])
    m = m[m["season"] == season]
    placeholder = (
        m["home_id"].isin(PLACEHOLDER_TEAM_IDS)
        | m["away_id"].isin(PLACEHOLDER_TEAM_IDS)
        | m["home_id"].isna()
        | m["away_id"].isna()
    )
    seen = fresh["game_id"] if "game_id" in fresh.columns else []
    stale = m.loc[placeholder & ~m["game_id"].isin(seen), "game_id"].tolist()
    # private to sdv-py, but it is the exact parser espn_cfb_schedule runs, so the
    # refetched row has the season file's columns; imported here so a rename only
    # breaks this refresh (logged by main()), not the season scrape
    from sportsdataverse._espn_schedule import _schedule_frame
    from sportsdataverse.cfb.cfb_schedule import scoreboard_event_parsing

    rows = []
    for game_id in stale:
        event = fetch_event(game_id, season)
        if str(event.get("id")) != str(game_id):  # {} after a failed fetch, or a renumbered game
            continue
        try:  # parse + cast per game: a missing int field (attendance) must cost only that game
            df = _schedule_frame([event], scoreboard_event_parsing, "cfb", week=True, return_as_pandas=True)
            rows.append(conform_to_master(df, master_path))
        except Exception as exc:
            _log(season).warning("refresh of game %s failed: %r", game_id, exc)
    # ponytail: conform_to_master re-reads the master per game; fine for ~20 bracket slots
    return pd.concat(rows, ignore_index=True) if rows else fresh.iloc[0:0]


def write_season(df: pd.DataFrame, season: int) -> None:
    (SCHED_DIR / "parquet").mkdir(parents=True, exist_ok=True)
    (SCHED_DIR / "csv").mkdir(parents=True, exist_ok=True)
    df.to_parquet(SCHED_DIR / "parquet" / f"cfb_schedule_{season}.parquet", index=False)
    df.to_csv(SCHED_DIR / "csv" / f"cfb_schedule_{season}.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("-s", "--start_year", type=int, default=most_recent_cfb_season())
    ap.add_argument("-e", "--end_year", type=int, default=None)
    ap.add_argument("-r", "--rescrape", type=str, default="false")
    args = ap.parse_args()
    end = args.end_year or args.start_year
    for season in range(args.start_year, end + 1):
        logger = get_logger("cfb_schedules", season)
        try:
            df = conform_to_master(fetch_season(season))
            write_season(df, season)
            merge_master(df)
            logger.info("schedules %s: %d games", season, len(df))
            # after the season merge, so a refetch failure cannot cost it
            refreshed = refresh_placeholders(df, season)
            if len(refreshed):
                merge_master(refreshed)
                logger.info(
                    "schedules %s: refreshed %d placeholder games",
                    season,
                    len(refreshed),
                )
        except Exception:
            logger.exception("schedules failed for %s", season)


if __name__ == "__main__":
    main()
