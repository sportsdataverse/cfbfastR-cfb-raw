# **cfbfastR-cfb-raw** <a href='https://cfbfastR.sportsdataverse.org/'><img alt="cfbfastR hex logo" src='https://raw.githubusercontent.com/sportsdataverse/cfbfastR/main/logo.png' align="right" width="20%" min-width="100px"/></a>

**Raw and enriched college football game JSON from ESPN, one file per game, 2001 to the current season.**

<!-- badges: start -->

[![scrape](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-raw/scrape_cfb_raw.yml?branch=main&label=scrape&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/scrape_cfb_raw.yml?query=branch%3Amain)
[![betting tests](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-raw/betting-tests.yml?branch=main&label=betting%20tests&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/betting-tests.yml?query=branch%3Amain)
[![orphan scripts](https://img.shields.io/github/actions/workflow/status/sportsdataverse/cfbfastR-cfb-raw/orphan_scripts.yml?branch=main&label=orphan%20scripts&logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/orphan_scripts.yml?query=branch%3Amain)
[![License: CC BY 4.0](https://img.shields.io/badge/License-CC%20BY%204.0-blue.svg?style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/blob/main/LICENSE)
[![Contributors](https://img.shields.io/github/contributors/sportsdataverse/cfbfastR-cfb-raw?style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/graphs/contributors)
[![GitHub stars](https://img.shields.io/github/stars/sportsdataverse/cfbfastR-cfb-raw?logo=github&style=for-the-badge)](https://github.com/sportsdataverse/cfbfastR-cfb-raw)
[![X Follow](https://img.shields.io/twitter/follow/SportsDataverse?color=blue&label=%40SportsDataverse&logo=x&style=for-the-badge)](https://x.com/SportsDataverse)

<!-- badges: end -->

This repository saves ESPN's answers and one enriched file per game. Tables, models and publishing are in
[`cfbfastR-cfb-data`](https://github.com/sportsdataverse/cfbfastR-cfb-data), and the finished tables are
[release files](https://github.com/sportsdataverse/sportsdataverse-data/releases). To load data, start there, with
[`cfbfastR`](https://cfbfastR.sportsdataverse.org) or with [`sportsdataverse-py`](https://py.sportsdataverse.org).

It is an unofficial copy. ESPN doesn't document this API, and it can change without notice.

## **Pipeline diagram**

```mermaid
flowchart LR
  E[ESPN APIs] -->|stages 01 to 03| S[teams, schedules, rosters]
  S --> P[stage 04<br/>one game at a time]
  E --> P
  P --> R[cfb/json/raw]
  P --> X[rosters, participants, betting,<br/>power index, team box extras]
  R --> F[cfb/json/final]
  X --> F
  R -->|stage 60, offline| F
  F --> D[cfbfastR-cfb-data]
  D -->|release upload| O[sportsdataverse-data releases]
```

`raw/` is a chosen set of fields from ESPN's game summary, saved unchanged. `final/` is the same game after `sportsdataverse-py` has parsed the plays and added
expected points (EPA), win probability (WPA) and QBR, with the extra files merged in. When the parser or a model changes, `final/` is
rebuilt from `raw/` with no requests.

## **What it produces**

Files kept per game, named by ESPN game id, with no season folders:

| Dataset | What it holds | Path | Seasons |
|---|---|---|---|
| Raw summary | The fields kept from ESPN's game summary | `cfb/json/raw/{game_id}.json` | 2001 to 2026 |
| Final game | Enriched plays, advanced box score, participants, rosters, betting and power index | `cfb/json/final/{game_id}.json` | 2001 to 2026 |
| Game rosters | Who was on each team's roster for the game | `cfb/game_rosters/json/{game_id}.json` | 2001 to 2026 |
| Play participants | The players ESPN links to each play | `cfb/play_participants/json/{game_id}.json` | 2001 to 2026 |
| Betting | The odds ESPN carries for the game | `cfb/betting/json/{game_id}.json` | 2001 to 2026 |
| Power index | ESPN's FPI values for the game | `cfb/power_index/json/{game_id}.json` | 2001 to 2026 |
| Team box extras | Team statistics the summary leaves out | `cfb/team_box_extra/json/{game_id}.json` | 2001 to 2026 |

A file can exist and be nearly empty. ESPN has power index and full odds only for recent seasons, and the scraper
asks for them from 2015 on. It has no officials or prop bets for college football.

Files kept per season, team or player:

| Dataset | Path | Seasons |
|---|---|---|
| Schedules | `cfb/schedules/parquet/cfb_schedule_{season}.parquet`, and `csv/` | 2001 to 2026 |
| Schedule master | `cfb/cfb_schedule_master.parquet` | All, in one file |
| Position list | `cfb/reference/positions.json` | One file |
| Teams and conferences | `cfb/teams/json/{season}.json` | 2001 to 2026 |
| Team rosters | `cfb/team_rosters/json/{season}/{team_id}.json` | 2026 on |
| Team season statistics | `cfb/team_stats/json/{season}/{season_type}/` | 2004 to 2026 |
| Player career statistics | `cfb/player_stats/json/{athlete_id}.json` | Whole career in each file |
| Conference standings | `cfb/standings/json/{fbs,fcs}/{season}.json` | 2024 and 2026 |
| ESPN QBR | `cfb/qbr/espn_qbr.parquet` | The season scraped last |
| Recruiting classes, 247Sports | `cfb/recruits/json/{class}/` | Classes of 2001 to 2027 |
| Recruiting classes, ESPN | `cfb/espn_recruits/json/{class}/` | Classes of 2027 and 2028 |

A season is the year it starts: 2025 includes the bowls and playoff games of January 2026.

## **Usage**

### **Read a game without cloning**

The tree holds more than 100,000 files, so fetch the ones you need instead of cloning it:

```python
import requests

BASE = "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/cfb"

game = requests.get(f"{BASE}/json/final/401628455.json", timeout=60).json()
print(len(game["plays"]))
```

Find game ids in the season's schedule:

```python
import polars as pl

schedule = pl.read_parquet(
    "https://raw.githubusercontent.com/sportsdataverse/cfbfastR-cfb-raw/main/"
    "cfb/schedules/parquet/cfb_schedule_2025.parquet"
)
```

### **Run the scrape**

```sh
uv sync                                             # once
source scripts/_venv.sh                             # sets $PY to this repository's Python
"$PY" python/espn_cfb_04_pbp_scrape.py -s 2024 -e 2024     # one stage, one season, no git
bash scripts/daily_cfb_scraper.sh -s 2026 -e 2026   # stages 01 to 09, then the current recruiting class
bash scripts/backfill_cfb.sh 2004                   # 2004 to the current season
```

`daily_cfb_scraper.sh` and `backfill_cfb.sh` commit and **push** each season. The stage scripts only write files. Games
already saved are skipped unless you pass `-r true`.

### **Rebuild the final files**

```sh
bash scripts/reprocess_cfb.sh -s 2015 -e 2015 -p false   # one season, local only
bash scripts/reprocess_cfb.sh -s 2004 -e 2025            # commits and pushes each season
```

Neither makes a request to ESPN, but both run `git pull` first. A game is skipped when its `processing_version` is already current; `-f` rebuilds it
anyway.

## **Repository layout**

<!-- BEGIN GENERATED: layout -->

```
cfbfastR-cfb-raw/
├── cfb/
│   ├── betting/
│   ├── espn_recruits/
│   ├── game_rosters/
│   ├── json/
│   ├── play_participants/
│   ├── player_stats/
│   ├── power_index/
│   ├── qbr/
│   └── … 8 more
├── dev/   # working notes, not part of the pipeline
├── docs/   # explainers, model reports and dataset docs
│   └── superpowers/
├── logs/   # per-run logs (gitignored where large)
├── ops/   # cron definitions and runbooks
│   └── oneoff/
├── python/   # Python pipeline stages, numbered in build order
│   ├── cfb_raw_scrape/
│   ├── __init__.py
│   ├── espn_cfb_01_teams_scrape.py
│   ├── espn_cfb_02_schedules_scrape.py
│   ├── espn_cfb_03_team_rosters_scrape.py
│   ├── espn_cfb_04_pbp_scrape.py
│   ├── espn_cfb_05_player_stats_scrape.py
│   ├── espn_cfb_06_team_stats_scrape.py
│   ├── espn_cfb_07_standings_scrape.py
│   ├── espn_cfb_08_qbr_scrape.py
│   ├── espn_cfb_09_power_index_scrape.py
│   ├── espn_cfb_50_recruits_scrape.py
│   ├── espn_cfb_51_player_core_scrape.py
│   ├── espn_cfb_52_espn_recruits_scrape.py
│   ├── espn_cfb_60_reprocess.py
│   ├── espn_cfb_61_reprocess_stale.py
│   └── … 3 more
├── scripts/   # bash drivers (the daily/weekly entry points)
│   ├── 50_scrape_recruits.sh
│   ├── _commit.sh
│   ├── _venv.sh
│   ├── backfill_cfb.sh
│   ├── backfill_team_stats.sh
│   ├── chunked_push.sh
│   ├── daily_cfb_scraper.sh
│   ├── espn_cfb.sh
│   ├── monthly_cfb_scraper.sh
│   ├── push_completed_seasons.sh
│   ├── reprocess_cfb.sh
│   ├── reprocess_chain.sh
│   ├── rescrape_cfb_full.sh
│   └── retry_degraded_games.sh
├── tests/   # test suite
│   ├── fixtures/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_betting.py
│   ├── test_default_season.py
│   ├── test_live_endpoints.py
│   ├── test_pregame_quotes.py
│   ├── test_qbr_scrape.py
│   ├── test_refreshers.py
│   ├── test_reprocess.py
│   ├── test_schedules.py
│   ├── test_scrape_cfb_recruits.py
│   ├── test_scrape_espn_recruits.py
│   ├── test_scrape_pbp.py
│   ├── test_scrape_player_core.py
│   ├── test_scrape_player_stats.py
│   └── … 6 more
└── tools/   # repo-local helper scripts
    └── hooks/
```

<!-- END GENERATED: layout -->

## **Reports & explainers**

- [docs/ESPN_ROSTERS.md](docs/ESPN_ROSTERS.md): where ESPN's rosters come from, their columns and their traps.

<!-- BEGIN GENERATED: reports -->

| Report | What it is | Last updated |
|---|---|---|
| _none yet_ | — | — |

<!-- END GENERATED: reports -->

## **Automation & status**

The daily scrape runs on the project's server, not in GitHub Actions. `scrape_cfb_raw.yml` is there for running a
range by hand. After each scrape the server tells `cfbfastR-cfb-data` to build; a push here starts nothing.
The releases below are some of those built from these files.

<!-- BEGIN GENERATED: status -->

| workflow | schedule | last run |
|---|---|---|
| [![betting-tests.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/betting-tests.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/betting-tests.yml) | on PR / dispatch | 2026-12-25 |
| [![cfbfastR_cfb_data_trigger.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/cfbfastR_cfb_data_trigger.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/cfbfastR_cfb_data_trigger.yml) | on dispatch | 2026-09-29 |
| [![orphan_scripts.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/orphan_scripts.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/orphan_scripts.yml) | on push / dispatch | 2026-12-25 |
| [![scrape_cfb_raw.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/scrape_cfb_raw.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/scrape_cfb_raw.yml) | on dispatch | 2026-12-20 |

| release tag | assets | size | last publish |
|---|---:|---:|---|
| [`espn_cfb_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_pbp) | 73 | 13,922.3 MB | 2026-12-25 |
| [`espn_cfb_model_pbp`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/espn_cfb_model_pbp) | 177 | 4,322.3 MB | 2026-12-25 |
| [`cfb_ratings`](https://github.com/sportsdataverse/sportsdataverse-data/releases/tag/cfb_ratings) | 74 | 1.2 MB | 2026-12-25 |

<!-- END GENERATED: status -->

## **Consumers**

[`cfbfastR-cfb-data`](https://github.com/sportsdataverse/cfbfastR-cfb-data) reads this tree and publishes the releases.
It also holds the model training code that used to be here.

Related repositories:

- [cfbfastR-cfb-data (builds, models and publishes)](https://github.com/sportsdataverse/cfbfastR-cfb-data)
- [cfbfastR-data (the older cfbfastR data repository)](https://github.com/sportsdataverse/cfbfastR-data)
- [sportsdataverse-data (holds the release files)](https://github.com/sportsdataverse/sportsdataverse-data)
- [cfbfastR (R package that loads them)](https://github.com/sportsdataverse/cfbfastR)
- [sportsdataverse-py (Python package that parses and loads them)](https://github.com/sportsdataverse/sportsdataverse-py)

## **Stage inventory**

Every numbered stage in `python/`:

- `python/espn_cfb_01_teams_scrape.py`: teams and conferences
- `python/espn_cfb_02_schedules_scrape.py`: schedules and the schedule master
- `python/espn_cfb_03_team_rosters_scrape.py`: team rosters
- `python/espn_cfb_04_pbp_scrape.py`: every per-game file
- `python/espn_cfb_05_player_stats_scrape.py`: player career statistics
- `python/espn_cfb_06_team_stats_scrape.py`: team season statistics
- `python/espn_cfb_07_standings_scrape.py`: conference standings
- `python/espn_cfb_08_qbr_scrape.py`: ESPN's QBR
- `python/espn_cfb_09_power_index_scrape.py`: refreshes the power index files
- `python/espn_cfb_50_recruits_scrape.py`: 247Sports recruiting classes
- `python/espn_cfb_51_player_core_scrape.py`: player identity records, monthly
- `python/espn_cfb_52_espn_recruits_scrape.py`: ESPN recruiting classes, monthly
- `python/espn_cfb_60_reprocess.py`: rebuilds final files from raw ones
- `python/espn_cfb_61_reprocess_stale.py`: the same for out-of-date games missing from the schedule master
- `python/espn_cfb_90_preflight_build.py`: checks the installed `sportsdataverse` before a long run
- `python/espn_cfb_91_verify_season_fill.py`: checks what a season's scrape saved
- `python/espn_cfb_92_filter_stale.py`: lists games whose final file is still out of date

## **Maintainer setup**

```sh
uv sync --dev
uv run pytest -q                 # offline; CFB_LIVE_TESTS=1 adds the ESPN ones
(for f in scripts/*.sh; do bash -n "$f" || exit 1; done)
```

- **After a `sportsdataverse` or `SCHEMA_REV` bump**, every final file is out of date. `scripts/reprocess_chain.sh`
  rebuilds them season by season, and `--data` then rebuilds **and publishes** `cfbfastR-cfb-data`. Read the
  checklist at the top of the script first. It covers the current season back to 2004; name older ones yourself, as in
  `SEASONS="2003 2002 2001" bash scripts/reprocess_chain.sh`.
- **Games missing from the schedule master** are skipped by that rebuild. `uv run python python/espn_cfb_61_reprocess_stale.py --dry-run`
  counts out-of-date final files by season, whether or not the game is in the schedule master; without `--dry-run` it
  rebuilds them and leaves the commit to you. Run it before `--data`.
- `SCHEMA_REV` is in `python/cfb_raw_scrape/_cfb_raw_utils.py`.
- **Pushing a large rebuild:** GitHub refuses a single commit of about 20,000 files. `scripts/chunked_push.sh` splits it.
  Don't run two git jobs here at once.
- **Full rescrape:** `scripts/rescrape_cfb_full.sh` takes days and picks up where it stopped.
  `scripts/retry_degraded_games.sh` then fetches the games ESPN failed on; `DRY_RUN=1` only lists them.
- `cfbfastR-cfb-data` calls the QBR scraper from its own workflow, so change its options in both places.

## **The SportsDataverse**

`cfbfastR-cfb-raw` is part of the [SportsDataverse](https://sportsdataverse.org/), a set of
open-source packages for sports data. It holds the game files behind the `espn_cfb_*` and `cfb_*` releases.

| Package | Sport / Scope |
|---|---|
| [**cfbfastR**](https://cfbfastR.sportsdataverse.org/) | College football |
| [**hoopR**](https://hoopR.sportsdataverse.org/) | Men's basketball (NBA and NCAA) |
| [**wehoop**](https://wehoop.sportsdataverse.org/) | Women's basketball (WNBA and NCAA) |
| [**fastRhockey**](https://fastRhockey.sportsdataverse.org/) | Hockey (NHL and PWHL) |
| [**baseballr**](https://billpetti.github.io/baseballr/) | Baseball (MLB, MiLB, NCAA) |
| [**softballR**](https://github.com/sportsdataverse/softballR) | College softball |
| [**oddsapiR**](https://oddsapiR.sportsdataverse.org/) | Sports betting odds |
| [**recruitR**](https://recruitR.sportsdataverse.org/) | College football recruiting |
| [**usfootballR**](https://usfootballR.sportsdataverse.org/) | US soccer |
| [**cfbseedR**](https://cfbseedR.sportsdataverse.org/) · [**cfb4th**](https://cfb4th.sportsdataverse.org/) | CFB playoff simulation · fourth-down decisions |
| [**cfbplotR**](https://cfbplotR.sportsdataverse.org/) · [**sdvplotR**](https://sdvplotR.sportsdataverse.org/) · [**sportyR**](https://sportyR.sportsdataverse.org/) | Logos, colors, tables · playing surfaces |
| [**sportsdataverse-R**](https://r.sportsdataverse.org/) | Umbrella R metapackage |
| [**sportsdataverse-py**](https://py.sportsdataverse.org/) · [**sportsdataverse.js**](https://js.sportsdataverse.org/) | Python and Node.js |

See the full ecosystem at [sportsdataverse.org](https://sportsdataverse.org/).

## **Follow the [SportsDataverse](https://x.com/SportsDataverse) on X and star this repo**

[![X Follow](https://img.shields.io/twitter/follow/SportsDataverse?color=blue&label=%40SportsDataverse&logo=x&style=for-the-badge)](https://x.com/SportsDataverse)

[![GitHub stars](https://img.shields.io/github/stars/sportsdataverse/cfbfastR-cfb-raw.svg?color=eee&logo=github&style=for-the-badge&label=Star%20cfbfastR--cfb--raw&maxAge=2592000)](https://github.com/sportsdataverse/cfbfastR-cfb-raw)

## **Our Authors**

- [Saiem Gilani](https://x.com/saiemgilani)
  <a href="https://x.com/saiemgilani" target="blank"><img src="https://img.shields.io/twitter/follow/saiemgilani?color=blue&label=%40saiemgilani&logo=x&style=for-the-badge" alt="@saiemgilani" /></a>
  <a href="https://github.com/saiemgilani" target="blank"><img src="https://img.shields.io/github/followers/saiemgilani?color=eee&logo=Github&style=for-the-badge" alt="@saiemgilani" /></a>

## **Citations**

To cite this data in publications, please use:

```bibtex
@misc{cfbfastR_cfb_raw,
  author = {Gilani, Saiem},
  title = {cfbfastR-cfb-raw: raw college football game JSON for the SportsDataverse},
  url = {https://github.com/sportsdataverse/cfbfastR-cfb-raw},
  year = {2026}
}
```

## **License**

The data in this repository and its releases is licensed under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); see [LICENSE](LICENSE). You may share and adapt SportsDataverse's part of it for any purpose, including commercially, as long as you give credit. Suggested credit: "Data: SportsDataverse (sportsdataverse.org), CC BY 4.0."

The license covers SportsDataverse's rights in the data: how it was collected, cleaned, joined and modeled. It doesn't grant rights a source holds itself, such as league or team names and logos or a provider's own terms, and it doesn't cover betting lines or odds that appear in the data.

How this applies to private research, commercial use and upstream providers' terms: see [DATA-USE.md](https://github.com/sportsdataverse/sportsdataverse-data/blob/main/DATA-USE.md).
