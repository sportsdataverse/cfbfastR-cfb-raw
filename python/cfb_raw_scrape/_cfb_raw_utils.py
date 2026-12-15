"""Shared helpers for cfbfastR-cfb-raw scrapers."""

from __future__ import annotations

import json
import logging
import math
import numbers
import os
import time
import uuid
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from importlib.metadata import distribution as _distribution
from importlib.metadata import version as _pkg_version
from pathlib import Path
from typing import Callable, Iterable

# Bump SCHEMA_REV whenever the final-JSON shape or enrichment inputs change in a way
# that should force a reprocess of already-built games.
#   rev 2: odds_override now sourced from the cfb_line_odds multi-book consensus
#          (cfb/odds_consensus.parquet) instead of the ESPN betting aux; EPA/WPA
#          spread inputs change, so every prior 0.0.69+1 final must rebuild.
#   rev 3: sdv-py main 7be22b5a -- #405 passer rows restored in the pass box,
#          #408 penalty_side / penalty_yards_net / EPA_penalty_direct + the EP/WP
#          end-state repairs, #413 late-insert reorder, #414 AirYds / aDOT /
#          CompAirYds / YAC / AirYdsPct on the pass + receiver box. Every
#          0.0.75+2 and 0.1.3+2 final must rebuild.
#   rev 4: sdv-py main f9e34851 -- #499 jersey-style special-teams text
#          ("#43 M.Chiumento punt 43 yards ...") left yds_punted / yds_kickoff /
#          yds_fg and the returner columns null; #493 live-drive dedupe, #494
#          deterministic box-score row order. Every 0.1.4+dd3e64a7.3 final must
#          rebuild. (Position ids are NOT restored by this: play_participants is
#          re-embedded from the stored aux, which predates *_position_id.)
#   rev 5: sdv-py main e00ce5c86 (#531) -- CFB processor fixes #503/#506/#517/#526/#532
#          (shared name/returner/FG-kicker clause regexes, penalty + play-type
#          repairs) and #508's special-teams derivation, which fills kick
#          distances and bare-punt returns the play text never states and records
#          provenance in the new yds_punted_source / yds_kickoff_source /
#          yds_punt_return_source columns. Every 0.1.4+f9e34851.4 final must rebuild.
#   rev 6: sdv-py main 9dc97e987 -- #538 (O3) stops crediting return-TD yardage to
#          the offense. football/espn_text.py gained before_turnover(), which the
#          rushing/receiving yardage extractors now read (CFB booked 82 yds_receiving
#          on a fumble returned 82 yards for a TD), and returned_for_touchdown(),
#          which gates pass_td / rush_td ahead of the type.text label branch -- ESPN
#          types 2005-2007 pick-sixes "Passing Touchdown", so summarize_passer booked
#          the thrower's own pick-six as a passing TD. CFB output changes (pass_td,
#          rush_td, yds_receiving, yds_rushing and the pass/rush box rows built from
#          them), so every 0.1.4+e00ce5c8.5 final must rebuild.
#   rev 7: sdv-py main c9215199 -- #554 (N38/C43) stops admin/timeout rows after a
#          score from carrying the realized EP. An `Official Timeout` (and the
#          other non-snap admin rows) inherited the scoring play's EP, so EP_start
#          / EP_end read 8.0 on roughly a tenth of games and EPA on the following
#          snap was computed off it. The V1 gate (sdv-py #553, packaged as
#          sportsdataverse.validation) is what surfaced it: ep.start_range and
#          ep.end_range_non_scoring were its top two blockers. EP/EPA output
#          changes on those rows, so every 0.1.4+9dc97e98.6 final must rebuild.
#          (N38 is the fix; nothing else in 9dc97e987..c9215199 touches the CFB
#          processor -- V1 itself only added an additive `validate=` kwarg.)
#   rev 8: sdv-py main 0dbba992e -- #597 drops ESPN stub echoes and stale drive
#          copies from the play feed (2007-2025 play counts change), #596 reads
#          "for N yards loss" as a loss in yds_rushed / yds_receiving, #595 score
#          repair anchors on the last accepted score (WP changes in every season),
#          #593 keeps rush/pass flags on 2025+ fumble text (havoc), plus the
#          try-row / return-TD work never reprocessed since rev 7 (#571, #580,
#          #585, #586, #587, #588) and the #567 dedupe. Every
#          0.1.4+c9215199.7 final must rebuild.
#   rev 9: sdv-py main 01d3c1ad6 -- GOP explainer wave 2: #624 a pick-six / fumble-return
#          TD is not the offense's conversion or TD, #627/#632 tackles credited to the
#          tackler's team and tackle share over scrimmage snaps, #628 one season usage
#          row per player, #629 pace over regulation drives, #630 neutral = score-and-
#          clock WP, #631 a completion with no stated gain takes statYardage (pass +
#          receiving yards), #625 gated xQBR retrain (exp_qbr), #626 overtime-aware WP
#          and end-of-regulation fourth-down states.
#          Plus #636: ESPN "& 0" downs take the goal-to-go distance from the
#          previous snap (EP/EPA/WP change on those rows).
#          Every 0.1.4+9a3acbe8.8 (and older) final must rebuild.
#   rev 10: sdv-py main 88acd48d2 -- #638 reunite rows the id sort filed in a later drive
#          (#637) + same-series goal-to-go, #639 same series stops at a new series
#          (overtime, scores, down resets), #642 blocked field goals keep ESPN's type
#          (#641: ~71 rows were a Penalty / an Extra Point Missed try / a lost return TD)
#          and null keys never twin a play copy, #643 2007-13 touchdowns filed as their
#          own kick get the snap's down (EP/EPA change on 248 rows, was down -1).
#          Every 0.1.4+01d3c1ad.9 (and older) final must rebuild.
#   rev 11: sdv-py main fac976933 -- #646 a play ends at the next play's clock: end.TimeSecsRem
#          was the PREVIOUS play's start clock (shift(1)), so every EP_end / after-state read an
#          earlier clock (a final kneel at 0:14 "ended" at 0:54: EPA -0.97, now -4.8); the last
#          play of a half / finished game ends at 0:00. EPA moves on most plays (median 0.009,
#          17% by >0.1). Every 0.1.4+88acd48d.10 (and older) final must rebuild.
#   rev 12: sdv-py main c48bf6dea -- #648 a returned kickoff ends at the receiving team's first
#          down: ESPN ends "Kickoff Return (Offense)" (2014 on) at down -1, and the EP / WP models
#          scored that end with no down (EP_end ~1 point below the next snap's EP_start). ~1.8
#          kickoffs a game, median EPA change 0.95. Every 0.1.4+fac97693.11 (and older) final
#          must rebuild.
#   rev 13: sdv-py main 99484724b -- #649 a play that ends a half / regulation / a finished game
#          leaves a possession worth nothing (EP_end 0; the game's last play was never flagged, the
#          play before a 0:00 snap was treated as the end), #651 scores ESPN marks but no text rule
#          named are typed from the row (~650: frozen-board pick-sixes, fumble returns), textless
#          copies (~180) and untyped admin rows (1,387) dropped. Every 0.1.4+c48bf6de.12 (and
#          older) final must rebuild. Locked at ea7c36d24 (#650 loader-schema docs on top) before
#          the rev-13 reprocess ran.
#   rev 14: REPROCESS run #2 (sdv-py quality program), sdv-py main 377094931b (0.2.0b1): devel-cfb
#          (#905-#925 end states / fumbles / row order, #946 strict odds flags, #966 half-end wp_after,
#          #1015 fumble recovering team), the CFB parity series #767-#778 (fumble recovery team, kneel
#          yards, pre-2014 penalties + XP flags, onside td_play, fumble_lost, 2012-13 touchbacks + OOB
#          35), #740 yards_per_dropback, #743 forced-try OT WP, devel-nfl's CFB hunks (line-yards
#          band, Timeout-ending end_of_half), #1025 football/attribution, Float64 EP/WP and Int64 ids.
#          Every rev-13 (and older) final must rebuild.
#   rev 15: REPROCESS run #3 (Phase 4), sdv-py main 2fdd0612af: #1036 live-feed snapshot copies dropped
#          before the corrupt-game size guard (11,893 duplicate rows in 709 games, 4 unenriched games),
#          #1042 one name per player + CFB OT timeouts + provider id NaN reads, #1052 fumbler capture,
#          #1053 OT drives counted once for timeout windows, #1054 fair catch beyond the 25 dead at the
#          spot, #1096 pos_score_pts = points scored on the play, #1245 sacks and kneel-downs count as
#          rushes in the box score (NCAA convention). Every rev-14 (and older) final must rebuild.
#   rev 16: sdv-py main 12555e0354: #1257 a replay review's account of the reversed call is no part of
#          the play (cleaned_text / td_play / fumble_vec read the ruling; 95 overturned touchdowns kept
#          their type, 96 reversed fumbles) and a lateral credits the catch, carry or return to the player
#          who made it (new lateral_play / lateral_player_name / lateral_player_id), #1258 a pass or sack
#          ESPN typed "Rush" takes the type its text names (36 rows), plus #1250 (Yahoo shangrila) and
#          #1251 (participant columns stay String). Every rev-15 (and older) final must rebuild.
#   rev 17: full local rebuild (2026-11-30), sdv-py main 9d7bfe0093: 48 CFB/football PRs since 12555e03 -- ESPN
#          participant slots (#1410), jersey/position for every actor slot (#1414), text-named tacklers (#1420),
#          holder/long snapper (#1426), play-text features (#1408), the QB hurrier (#1393), play_id (#1390),
#          season_type (#1391/#1397), cfbfastR parity follow-ups incl. scoring-play types (#1429), fumble roles
#          from ESPN participants where the text agrees (#1443), no CFP seed for non-FBS (#1445).
#          Every rev-16 (and older) final must rebuild.
#   rev 18: full local rebuild pass 2 (2026-12-01), sdv-py main 1f618145b7: the retrained CFB models (#1448) --
#          EP / WP spread + naive / FG / xpass / 2-pt / CP (both) refit on the 2004-2026 rev-17 corpus, the WP
#          overtime correction refit, and the 2H-kickoff booster shim retired (the WP boosters now read the corrected
#          flag). EPA / WP / CPOE in every final change. Every rev-17 (and older) final must rebuild.
#   rev 19: full local rebuild pass 2 restart (2026-12-01), sdv-py main 064a3c5d75: #1449 toggles the fourth-down
#          2H-kickoff flag once on a possession flip (two sequential np.where calls zeroed it, biasing first-half
#          go_boost / fourth_down_recommendation on the retrained WP). Every rev-18 final must rebuild.
#   rev 20: xQBR refit (2026-12-02), sdv-py main 42e106e88a: #1460 + #1461 swap the bundled qbr_model.ubj for a gated refit
#          on the post-retrain EPA, so every final's advBoxScore exp_qbr changes. Every rev-19 final must rebuild.
#   rev 21: fourth-down refit (2026-12-02), sdv-py main 28449c7ab3: #1463 ships the R3 fd_model refit, so every
#          final's go_boost / fourth_down_recommendation / go_wp / fg_wp / punt_wp change. Every rev-20 final must rebuild.
#   rev 22: NM-0058 producer-fix reprocess (2026-12-11), sdv-py v0.2.0 2d7d1ee0df (14 commits from 9ee5e25e). For CFB:
#          #1618 (NM-0293: Penalty pass/completion flags, kneel-down and period-0 repairs, series and down/distance fixes),
#          #1628 (NM-0319: runs and passes ESPN files at down 0 or at the 0/100 get a spot and down from the text, the
#          drive's last snap or the touchback), #1624 (shared football flags typed when a column is all null) and #1625
#          (college fei_* league-relative, read by cfb-data's ratings stages, not the finals). The rows those PRs touch
#          change flags, spots, downs and EP/EPA/WP/WPA; every final restamps. Every rev-21 final must rebuild.
#   rev 23: NM-0058 relaunch (2026-12-12), sdv-py main a3047fcd5f (12 commits past 2d7d1ee0). For CFB: #1647 (NM-0405: the
#          play-by-play ends on the header final: score re-booked on kickoffs, a running score rebuilt from the scoring
#          summary, late filings after the end of regulation, score-difference columns from the repaired score), #1637 (two-point
#          model refit on every try), #1644 (two_point_conv_result follows the scoreboard), #1646 (2026-12-12 FG and two-point
#          refits) and #1638 (cfb_game_excitement). Scores, play order, EP/EPA/WP/WPA and the FG/two-point columns change;
#          every final restamps. Every rev-22 final must rebuild.
#   rev 24: odds availability flags (ACC-2026-0112): every odds_override now carries overUnderAvailable (the
#          consensus's own flag, else the betting aux's), so no final's plays carry it null; the rebuilt
#          odds_consensus.parquet adds the column with its five prior columns unchanged. Model inputs, EP/EPA/WP/WPA
#          unchanged. Every rev-23 final (overUnderAvailable null on every play) must rebuild.
SCHEMA_REV = 24
try:
    _SDV_VERSION = _pkg_version("sportsdataverse")
except Exception:  # noqa: BLE001
    _SDV_VERSION = "0.0.0"


def _sdv_git_sha() -> str:
    """Short commit of a git-installed sportsdataverse; "" for a PyPI install.

    This repo tracks sdv-py's main branch, so the version string alone
    (0.1.3 across #405..#414) cannot tell two library states apart -- the
    2026-08-06 and 08-29 lock bumps left every final's stamp unchanged and
    reprocess skipped all of them.
    """
    try:
        raw = _distribution("sportsdataverse").read_text("direct_url.json") or "{}"
        return str(json.loads(raw).get("vcs_info", {}).get("commit_id", ""))[:8]
    except Exception:  # noqa: BLE001
        return ""


# NOTE: sportsdataverse exposes no __version__ attribute; use importlib.metadata.
# Local segment is "<sha>.<rev>" for a git install, "<rev>" for PyPI.
PROCESSING_VERSION = f"{_SDV_VERSION}+" + ".".join(
    p for p in (_sdv_git_sha(), str(SCHEMA_REV)) if p
)


def get_logger(name: str, year: int | str) -> logging.Logger:
    Path("logs").mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"{name}_{year}")
    if logger.handlers:
        return logger
    logger.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    fh = logging.FileHandler(f"logs/{name}_logfile_{year}.log")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def json_safe(o):
    """Recursively coerce a value into a STANDARDS-VALID-JSON-serializable form.

    Python's json emits bare ``NaN``/``Infinity`` literals for float nan/inf, which are
    NOT valid JSON — Python can re-read them, but R (jsonlite), JS, Go, etc. reject the
    file. Since the `final` JSON contract is consumed cross-language (the R `-data` repo),
    we map nan/±inf -> null and normalize numpy/Decimal reals to plain float/int here.
    """
    if isinstance(o, dict):
        return {k: json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [json_safe(v) for v in o]
    if isinstance(o, bool):
        return o
    if isinstance(o, numbers.Integral):
        return int(o)
    if isinstance(o, numbers.Real):
        f = float(o)
        return None if (math.isnan(f) or math.isinf(f)) else f
    return o


def write_json_atomic(obj, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Per-writer unique temp: a fixed "{path}.tmp" RACES when two processes write the
    # same game concurrently -- one's os.replace consumes the shared temp, the other's
    # then FileNotFoundErrors. pid+uuid makes each writer's temp private; the final
    # os.replace stays atomic and is harmlessly last-writer-wins on the destination.
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}-{uuid.uuid4().hex[:8]}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            # allow_nan=False guarantees a valid-JSON failure rather than a silent NaN literal;
            # json_safe has already removed nan/inf, so this never raises in practice.
            json.dump(
                json_safe(obj), f, separators=(",", ":"), default=str, allow_nan=False
            )
        # On Windows the parallel scraper intermittently hits WinError 32 (PermissionError) here
        # when AV / the NTFS change journal briefly locks the .tmp or destination; os.replace is
        # atomic on Linux and never sees this. Retry a bounded number of times with a short
        # increasing backoff, then re-raise so a genuine permission problem still surfaces.
        _REPLACE_ATTEMPTS = 5
        for attempt in range(_REPLACE_ATTEMPTS):
            try:
                os.replace(tmp, path)
                break
            except PermissionError:
                if attempt == _REPLACE_ATTEMPTS - 1:
                    raise
                time.sleep(0.1 * (attempt + 1))
    finally:
        # never leave a private temp behind on a failed write
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass


def write_json_guarded(
    obj, path: str | Path, *, min_ratio: float = 0.5, logger=None
) -> bool:
    """Write ``obj`` unless doing so would replace a substantially larger file.

    ESPN intermittently answers a rescrape with a 5xx-degraded or empty body.
    ``espn_cfb_pbp(raw=True)`` turns that into a near-empty allowlist dict, and
    writing it unconditionally CLOBBERS good banked data. Observed in the 2004
    pilot: 11 games went from 54KB-414KB down to a 251-byte stub, taking 16
    collateral betting/team_box_extra files with them, against a background of
    12x HTTP 429 and 154x 5xx.

    A rescrape must never leave the tree worse than it found it, so a write that
    would shrink an existing file below ``min_ratio`` of its current size is
    refused and the good data is kept. Growth and modest shrinkage (real content
    changes) pass through untouched.

    Returns True if the file was written, False if the write was refused.
    """
    path = Path(path)
    payload = json.dumps(
        json_safe(obj), separators=(",", ":"), default=str, allow_nan=False
    )
    new_bytes = len(payload.encode("utf-8"))
    if path.exists():
        old_bytes = path.stat().st_size
        if old_bytes > 0 and new_bytes < min_ratio * old_bytes:
            if logger is not None:
                logger.warning(
                    "REFUSED degraded write %s: %d -> %d bytes (%.0f%% of existing); keeping banked copy",
                    path,
                    old_bytes,
                    new_bytes,
                    100.0 * new_bytes / old_bytes,
                )
            return False
    write_json_atomic(obj, path)
    return True


def stamp(obj, *, game_id: int, season: int, week=None):
    """Attach self-describing identity. Dicts get keys merged; lists are wrapped."""
    meta = {"game_id": game_id, "season": season, "week": week}
    if isinstance(obj, dict):
        return {**obj, **meta}
    return {**meta, "data": obj}


def most_recent_cfb_season(now: datetime | None = None) -> int:
    now = now or datetime.now(timezone.utc)
    # CFB season rolls over in August; before August belongs to the prior season year.
    return now.year if now.month >= 8 else now.year - 1


def _safe(
    fn: Callable, *args, logger: logging.Logger | None = None, default=None, **kwargs
):
    """Call fn, returning `default` (and logging) on any exception."""
    try:
        return fn(*args, **kwargs)
    except Exception:  # noqa: BLE001 - intentional broad guard around a single extra
        if logger is not None:
            logger.exception(
                "extra fetch failed: %s%s", getattr(fn, "__name__", fn), args
            )
        return default


def run_pool(
    fn: Callable,
    items: Iterable,
    *,
    kind: str = "process",
    workers: int | None = None,
    desc: str | None = None,
) -> list:
    items = list(items)
    if not items:
        return []
    if workers is None:
        workers = max(1, (os.cpu_count() or 2) - 2)
    Executor = ProcessPoolExecutor if kind == "process" else ThreadPoolExecutor
    results = []
    try:
        from tqdm import tqdm
    except Exception:  # noqa: BLE001
        tqdm = None
    # spawn, never fork: polars/rayon is already initialised in the parent, and
    # forked workers inherit its locked thread pool -- observed 2026-08-29 as a
    # 0%-CPU pool stuck at 0/948 for 45 min. Thread pools take no context.
    kwargs = {}
    if kind == "process":
        import multiprocessing

        kwargs["mp_context"] = multiprocessing.get_context("spawn")
    with Executor(max_workers=workers, **kwargs) as ex:
        futures = {ex.submit(fn, it): it for it in items}
        it = as_completed(futures)
        if tqdm is not None:
            it = tqdm(it, total=len(futures), desc=desc)
        for fut in it:
            results.append(fut.result())
    return results


def load_schedule_master(path: str = "cfb/cfb_schedule_master.parquet"):
    import pandas as pd

    return pd.read_parquet(path)


def games_for_seasons(master, start: int, end: int) -> list[int]:
    df = master[(master["season"] >= start) & (master["season"] <= end)]
    return df["game_id"].astype(int).unique().tolist()


def status_state(doc: dict) -> str | None:
    """ESPN game state -- ``"pre"`` | ``"in"`` | ``"post"`` -- or None if absent.

    Reads the same place in an ESPN summary and in a banked final, so the scraper's
    in-flight guards and the undone test below cannot drift apart.
    """
    comp = ((doc.get("header") or {}).get("competitions") or [{}])[0] or {}
    return ((comp.get("status") or {}).get("type") or {}).get("state")


def final_is_unfinished(path: Path) -> bool:
    """True when a banked final is a snapshot of a game still IN FLIGHT.

    ESPN's own status is the whole test: ``pre`` or ``in`` means the summary was
    fetched before the game ended, so what is banked is not the game.

    * ``pre`` -- fetched before kickoff, no plays at all. ``download_game`` used
      to bank these; the 2026-08-02 full-history reprocess (a230f2d50) banked
      946, one per unplayed 2026 game.
    * ``in`` -- fetched mid-game, carrying only the plays run so far. This is the
      one a play-count test cannot see: 401856682 (OSU @ TEX, 2026-09-12) banked
      26 plays at 5:39 of the 1st quarter, and because it HAD plays the old
      pre-game-only test called it a completed scrape. ``filter_undone`` then
      skipped it every night for the rest of the season while the job stayed
      green -- 101 of the 185 played 2026 games were stale this way. The daily
      cron fires at 04:05 UTC, part-way through the late west-coast window, so
      an unfinished night game is the normal case here, not an edge case.

    The test is deliberately NOT "zero plays", and NOT a play-count floor: a
    finished game with no ESPN play-by-play source legitimately banks
    ``count == 0`` (e.g. 242410193), and a finished game's play count has no
    known minimum. Equally, a MISSING status is not evidence of an unfinished
    game -- absence of the signal leaves the game alone, or every header-less
    historical final would re-scrape every day forever.
    """
    try:
        data = json.loads(path.read_bytes())
        if status_state(data) in ("pre", "in"):
            return True
        int(data.get("count") or 0)  # non-numeric count -> not a usable scrape
        return False
    except Exception:  # noqa: BLE001 - unreadable OR malformed: not a usable scrape
        return True


def filter_undone(
    games, dir: str = "cfb/json/final", rescrape: bool = False
) -> list[int]:
    if rescrape:
        return list(games)
    d = Path(dir)
    # ponytail: this parses each banked final -- measured 22s across a 958-game
    # season, against a scrape that runs for minutes. If that stops being cheap,
    # read only the stamped `count`/`header.status` keys instead of the whole doc.
    out = []
    for g in games:
        f = d / f"{g}.json"
        if not f.exists() or final_is_unfinished(f):
            out.append(g)
    return out


def read_ids_file(ids_file: str) -> set[int]:
    """Parse a whitespace-separated game-id list once.

    Split out from ``filter_ids_file`` because the caller loops SEASONS: re-reading
    and re-parsing the same file per season is pure waste on a wide -s/-e range,
    which is exactly what the degraded-retry driver runs.
    """
    return {
        int(tok)
        for tok in Path(ids_file).read_text(encoding="utf-8").split()
        if tok.strip()
    }


def filter_ids_file(games, ids_file: str) -> list[int]:
    """Return only the games named in ``ids_file`` (whitespace-separated ids).

    A targeted recovery pass: `scripts/retry_degraded_games.sh` harvests degraded
    game ids out of the scrape logs and hands them back to be re-fetched.

    Intersected with the season's schedule on purpose -- a stray or mistyped id
    must not send the scraper after a game that is not in this season, and the
    caller loops seasons, so each season takes only its own share of the list.
    """
    return [g for g in games if g in read_ids_file(ids_file)]


def hollow_game_ids(failures_csv: str = "logs/scrape_failures.csv") -> set[int]:
    """Return game IDs recorded as hollow_extras in scrape_failures.csv."""
    import csv as _csv

    p = Path(failures_csv)
    if not p.exists():
        return set()
    with p.open() as f:
        return {
            int(row["game_id"])
            for row in _csv.DictReader(f)
            if row.get("issue") == "hollow_extras"
        }


def filter_hollow(games, failures_csv: str = "logs/scrape_failures.csv") -> list[int]:
    """Return only games flagged as hollow_extras (or no_final) in scrape_failures.csv."""
    import csv as _csv

    p = Path(failures_csv)
    if not p.exists():
        raise FileNotFoundError(
            f"Run scrape_failures.py first to generate {failures_csv}"
        )
    with p.open() as f:
        flagged = {int(row["game_id"]) for row in _csv.DictReader(f)}
    game_set = set(games)
    return [g for g in games if g in flagged and g in game_set]


def season_type_from_raw(raw: dict):
    """Best-effort integer season_type from an ESPN summary, or None.
    ESPN places it inconsistently (header.season.type as int or dict, or
    header.competitions[0].type.id)."""
    hdr = raw.get("header", {}) or {}
    st = hdr.get("season", {})
    if isinstance(st, dict):
        val = st.get("type")
        if isinstance(val, dict):
            val = val.get("type") or val.get("id")
        if val is not None:
            try:
                return int(val)
            except (TypeError, ValueError):
                pass
    comps = hdr.get("competitions") or [{}]
    t = comps[0].get("type", {}) if comps else {}
    if isinstance(t, dict) and t.get("id") is not None:
        try:
            return int(t["id"])
        except (TypeError, ValueError):
            pass
    return None


def is_recruiting_class_final(year: int, today=None) -> bool:
    """True once recruiting class `year` can no longer gain recruits.

    Shared by stage 50 (247Sports) and stage 52 (ESPN) so the two producers
    cannot drift into different ideas of when a class is closed.

    A class signs in December of ``year - 1`` (early period) and February of
    ``year`` (traditional), with late additions after. April of the class year
    is the conservative line.

    This exists because a completion MARKER is not finality. Stage 50 treated
    "the manifest exists" as done, so the 2027 class was banked complete on
    2026-08-06 at 4,779 rows -- against signed classes of 5,678-5,952 -- and
    would never have refreshed through its own signing day.
    """
    from datetime import date

    today = today or date.today()
    return (today.year, today.month) >= (year, 4)
