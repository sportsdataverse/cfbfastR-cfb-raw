#!/bin/bash
# Scrape raw CFB datasets per season (schedules -> json[+all aux/extras]).
# Usage: bash scripts/daily_cfb_scraper.sh [-s 2026 -e 2026] [-r false] [-h false]
#   (no -s/-e: the current season, see "Season resolution" below)
set -uo pipefail

# Season resolution. With -s/-e omitted the run scrapes the current CFB season,
# so the crontab need not hard-code a year; an explicit -s/-e always wins, and
# either one alone sets both ends. CFB seasons are named by the year they START
# (2026 = the fall 2026 season, its January bowls and CFP title game included)
# and roll over on August 1 (UTC): Aug-Dec of year Y -> Y, Jan-Jul -> Y-1. Same
# rule as this repo's python/cfb_raw_scrape/_cfb_raw_utils.py
# most_recent_cfb_season(), which scrape_cfb_raw.yml uses for its default year
# (tests/test_default_season.py holds the two to parity).
#   check: bash scripts/daily_cfb_scraper.sh --print-season [-s 2026 -e 2026]
#          parses the arguments, prints the resolved values and exits: no scrape,
#          no interpreter, no proxy credentials, no git.
# SDV_SEASON_DATE=YYYY-MM-DD stands in for today (tests and what-if checks).
# Arguments are parsed BEFORE the interpreter and proxy setup below so that
# --print-season has no side effects.
sdv_current_season() {
  local today="${SDV_SEASON_DATE:-$(date -u +%Y-%m-%d)}"
  if ! [[ "$today" =~ ^[0-9]{4}-(0[1-9]|1[0-2])-(0[1-9]|[12][0-9]|3[01])$ ]]; then
    echo "ERROR: season date must be YYYY-MM-DD, got '$today'" >&2
    return 1
  fi
  local year=$((10#${today:0:4})) month=$((10#${today:5:2}))
  if [ "$month" -ge 8 ]; then echo "$year"; else echo $((year - 1)); fi
}

PRINT_SEASON=false
_args=()
for _a in "$@"; do
  if [ "$_a" = "--print-season" ]; then PRINT_SEASON=true; else _args+=("$_a"); fi
done
set -- ${_args[@]+"${_args[@]}"}

while getopts s:e:r:h: flag; do
  case "${flag}" in
    s) START_YEAR=${OPTARG};;
    e) END_YEAR=${OPTARG};;
    r) RESCRAPE=${OPTARG};;
    h) HOLLOW=${OPTARG};;
    # An unknown or malformed option (e.g. --print-season=true) stops here
    # instead of falling through into a live run.
    \?) echo "usage: bash scripts/daily_cfb_scraper.sh [--print-season] [-s YYYY -e YYYY] [-r true|false] [-h true|false]" >&2; exit 2;;
  esac
done
# getopts stops at the first non-option word; a leftover one (a bare year, an
# em-dash flag) would otherwise run the default season unasked.
shift $((OPTIND - 1))
if [ $# -gt 0 ]; then
  echo "unexpected argument: $1" >&2; echo "usage: bash scripts/daily_cfb_scraper.sh [--print-season] [-s YYYY -e YYYY] [-r true|false] [-h true|false]" >&2; exit 2
fi
if [ -z "${START_YEAR:-}" ] && [ -z "${END_YEAR:-}" ]; then
  START_YEAR=$(sdv_current_season) || exit 2
fi
START_YEAR=${START_YEAR:-$END_YEAR}
END_YEAR=${END_YEAR:-$START_YEAR}
RESCRAPE=${RESCRAPE:-false}
HOLLOW=${HOLLOW:-false}
# getopts takes the next word as an option's value even when it is another
# flag (-s -e 2027 sets START_YEAR=-e), so check the resolved values too.
if ! [[ "$START_YEAR" =~ ^[0-9]{4}$ && "$END_YEAR" =~ ^[0-9]{4}$ ]] || [[ "$RESCRAPE" == -* || "$HOLLOW" == -* ]]; then
  echo "invalid arguments: START_YEAR='$START_YEAR' END_YEAR='$END_YEAR' RESCRAPE='$RESCRAPE' HOLLOW='$HOLLOW'" >&2
  echo "usage: bash scripts/daily_cfb_scraper.sh [--print-season] [-s YYYY -e YYYY] [-r true|false] [-h true|false]" >&2; exit 2
fi
if [ "$PRINT_SEASON" = true ]; then
  printf 'START_YEAR=%s\nEND_YEAR=%s\nRESCRAPE=%s\nHOLLOW=%s\n' \
    "$START_YEAR" "$END_YEAR" "$RESCRAPE" "$HOLLOW"
  exit 0
fi
echo "Seasons set to: $START_YEAR-$END_YEAR"

# Resolve this repo's interpreter (never `uv run` in a long job -- it re-syncs).
# shellcheck source=scripts/_venv.sh
source "$(dirname "${BASH_SOURCE[0]}")/_venv.sh"

# ESPN Site API refusing both of its hosts (site.api.espn.com 403s DigitalOcean IPs since
# 2026-12-03): sportsdataverse-py retries site.web.api.espn.com (#1476), then the request
# through ProxyBonanza, then Decodo (SDV_PY_ESPN_PROXY, #1517). Credentials come from
# ~/.Renviron at call time (Python never reads it); an already-exported value wins, and
# nothing is printed. Same block as hoopR-mbb-raw's daily_mbb_scraper.sh.
export SDV_PY_ESPN_PROXY="${SDV_PY_ESPN_PROXY:-1}"
RENV="${HOME}/.Renviron"
for v in PROXY_KEY PROXY_PKG DECODO_USER_NAME DECODO_PASSWORD; do
  if [ -z "${!v:-}" ] && [ -f "$RENV" ]; then
    export "$v=$(grep -E "^$v=" "$RENV" | head -1 | cut -d= -f2- | tr -d '"\r')"
  fi
done
mkdir -p logs


# Commit + push, surviving a remote that moved while the build was running.
#
# The previous form pulled BEFORE staging, which can only ever abort: the build
# has just rewritten the tracked parquet/csv files, so `git pull` refuses with
# "Your local changes would be overwritten by merge". It then committed anyway,
# pushed into a non-fast-forward rejection, and swallowed all of it in
# `>/dev/null` with no rc check -- a GREEN job that published nothing. See
# wehoop-wnba-data runs 32192069433 + 32192069566 (2026-08-18).
#
# Order matters: stage and commit FIRST so the tree is clean, and only then
# reconcile with origin. `rebase --merge` rather than `pull --rebase` because
# git's default am backend base64-encodes every parquet blob it replays.
# shellcheck source=scripts/_commit.sh
source "$(dirname "${BASH_SOURCE[0]}")/_commit.sh"

SEASON_LOGS=()
for i in $(seq "${START_YEAR}" "${END_YEAR}"); do
  TMPLOG=$(mktemp "/tmp/cfb_raw_${i}.XXXXXX.log")
  {
    git pull >/dev/null
    git config --local user.email "action@github.com"
    git config --local user.name "Github Action"
    # Cold-start execution order (see any stage docstring for the full list).
    # 01 teams first: reference data with no upstream, and the extended
    # schedule/team-info interface will read it.
    "$PY" python/espn_cfb_01_teams_scrape.py -s "$i" -e "$i" -r "$RESCRAPE" \
      || echo "!! teams scrape failed for $i (non-fatal)"
    # 02 schedules is the game-id gate -- everything below needs the master.
    "$PY" python/espn_cfb_02_schedules_scrape.py -s "$i" -e "$i" -r "$RESCRAPE"
    # 04 game_rosters and 05 play_participants are NOT in the daily loop, and
    # that is deliberate: scrape_cfb_pbp already fetches both per game
    # (_rosters / _participants) and embeds them in the json/final payload, so
    # running the standalone stages here would fetch the SAME data twice --
    # doubling a ~250 Core v2 $ref fan-out per game against an endpoint that
    # 403s under load. They remain as standalone stages for backfilling their
    # own cfb/game_rosters and cfb/play_participants trees.
    # 03 team_rosters -- reads 02 schedules? no: it reads 01 TEAMS for its id
    # list, so it must follow 01. Current-season only by construction; it
    # refuses to bank a season the endpoint cannot serve.
    "$PY" python/espn_cfb_03_team_rosters_scrape.py -s "$i" -e "$i" -r "$RESCRAPE" || echo "!! team_rosters scrape failed for $i (non-fatal)"
    # 04 pbp -- the expensive stage, and the one the others feed.
    "$PY" python/espn_cfb_04_pbp_scrape.py -s "$i" -e "$i" -r "$RESCRAPE" --hollow "$HOLLOW"
    # 06 team_stats -- Core v2, season AND type in the path. Reads 01 teams for
    # its id list. ~264 teams x 2 types, cheap.
    "$PY" python/espn_cfb_06_team_stats_scrape.py -s "$i" -e "$i" -r "$RESCRAPE"       || echo "!! team_stats scrape failed for $i (non-fatal)"
    # 07 standings -- season-keyed, one call for the whole conference tree.
    "$PY" python/espn_cfb_07_standings_scrape.py -s "$i" -e "$i" -r "$RESCRAPE" || echo "!! standings scrape failed for $i (non-fatal)"
    "$PY" python/espn_cfb_08_qbr_scrape.py -s "$i" -e "$i" \
      || echo "!! qbr scrape failed for $i (non-fatal)"
    "$PY" python/espn_cfb_09_power_index_scrape.py -s "$i" -e "$i" -r "$RESCRAPE" \
      || echo "!! power_index scrape failed for $i (non-fatal)"
    # 05 player_stats -- MUST follow 04: it reads cfb/game_rosters for its
    # athlete-id list. Athlete-keyed (ESPN ignores the season param and returns
    # the whole career), and a career GROWS, so every athlete in a live season
    # re-fetches: ~27k requests in-season, ~0 out of season. That is the
    # expensive part of this loop after pbp -- move it to a weekly cadence if
    # the daily window gets tight.
    # LAST, after 09: those ~27k requests take 2 to 4 minutes, and ESPN then refuses
    # this server on the same host for a few more. Run before 06, it cost team_stats 69 to
    # 237 of its 556 pages in 13 of 14 runs (2026-12-20 to 2026-12-30); 08 qbr uses that
    # host too. No stage above reads its files.
    "$PY" python/espn_cfb_05_player_stats_scrape.py -s "$i" -e "$i" -r "$RESCRAPE"       || echo "!! player_stats scrape failed for $i (non-fatal)"
    sdv_commit_push "CFB Raw Update (Start: $i End: $i)" cfb || PUSH_RC=1
  } 2>&1 | tee "$TMPLOG"
  cp "$TMPLOG" "logs/cfb_raw_logfile_${i}.log"
  # Every stage writes its own canonical per-season log via get_logger; one
  # commit carries all of them plus the driver log. Verified against each
  # stage's get_logger(): pbp logs as cfb_json, and qbr has NO get_logger at all
  # (0 tracked logs) so it is deliberately absent. game_rosters /
  # play_participants are not here because they are not in the loop -- see the
  # comment above.
  #
  # ONE commit, not one per log: every push to main dispatches
  # cfbfastR-cfb-data, and the old per-stage loop fired ~10 dispatches per run
  # (GitHub collapses the queue, but it also cancelled the data-carrying run).
  # NOT `pull --rebase`: git's default am backend base64-encodes every blob it
  # replays, and this repo's .git is ~20 GB of parquet/JSON -- it stalls. The
  # merge backend replays by tree instead. (rebase.backend=merge is not an
  # option: it landed in git 2.26 and the scrape host runs 2.25.1.)
  SEASON_LOGS+=("logs/cfb_raw_logfile_${i}.log")
  for stage in cfb_teams cfb_schedules cfb_team_rosters cfb_json cfb_player_stats cfb_team_stats cfb_standings cfb_power_index; do
    [ -f "logs/${stage}_logfile_${i}.log" ] && SEASON_LOGS+=("logs/${stage}_logfile_${i}.log")
  done
  rm -f "$TMPLOG"
done

# Recruiting: CLASS-year keyed, not game-season keyed, so it runs ONCE here
# rather than inside the loop above -- iterating it per game season would
# re-scrape the same signing class N times.
#
# Cheap by construction: a signed class is immutable, so every prior year is
# skipped on sight and only the current cycle actually fetches (~4 min).
#
# Failure-isolated on purpose. Recruiting is a side dataset; 247 being down or
# rate-limiting must never fail the game-data run that is this script's job.
{
  # PUSH=false: the recruits log rides the single log commit below instead of
  # its own push (and its own downstream dispatch).
  PUSH=false bash scripts/50_scrape_recruits.sh || echo "!! recruits scrape failed (non-fatal)"
  # Deliberately NOT `|| PUSH_RC=1`: a 247 outage must not fail the game-data
  # run. But it does get the retry + sync, so a moved origin no longer silently
  # discards the signing class.
  sdv_commit_push "CFB Recruits Update" cfb/recruits || echo "!! recruits push failed (non-fatal)"
} 2>&1 | tee -a "$(mktemp "/tmp/cfb_recruits_daily.XXXXXX.log")"

# All run logs in ONE commit (see the SEASON_LOGS comment above). Keyed to the
# LAST game season so the message still parses downstream.
# git add aborts on a pathspec that matches nothing, so only add what exists.
for f in logs/cfb_recruits_logfile_*.log; do [ -f "$f" ] && SEASON_LOGS+=("$f"); done
sdv_commit_push "CFB Raw log update (Start: ${START_YEAR} End: ${END_YEAR})" "${SEASON_LOGS[@]}" || PUSH_RC=1

# A rejected push is a FAILED run, not a green one. Release assets upload on a
# separate path and can succeed while the repo mirror is left stale.
if [ "${PUSH_RC:-0}" != "0" ]; then
  echo "::error ::At least one commit failed to reach origin; the repo mirror is stale."
  exit 1
fi
