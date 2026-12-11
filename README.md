# cfbfastR-cfb-raw

Raw + enriched college-football game JSON, scraped from ESPN via `sportsdataverse`.


## Pipeline diagrams

```mermaid
graph LR;
    E[ESPN APIs] --> A[cfbfastR-cfb-raw];
    A --> F[cfb/json/final per-game JSON];
    F --> D[cfbfastR-cfb-data];
    D --> T1[espn_cfb_model_artifacts];
    D --> T2[espn_cfb_model_pbp];
    D --> T3[cfb_ratings];
    D --> T4[cfb_recruiting_proj];
```

```mermaid
flowchart TB;
    subgraph RAW[cfbfastR-cfb-raw];
        direction TB;
        R5[scripts/daily_cfb_scraper.sh] --> R1;
        R1[python/espn_cfb_01_teams_scrape.py ... 09_power_index_scrape.py] --> R2[python/espn_cfb_50_recruits_scrape.py ... 52_espn_recruits_scrape.py];
        R2 --> R3[python/espn_cfb_60_reprocess.py / 61_reprocess_stale.py];
        R3 --> R4[python/espn_cfb_90_preflight_build.py ... 92_filter_stale.py];
    end;
    subgraph DATA[cfbfastR-cfb-data];
        direction TB;
        D1[python/espn_cfb_01_pbp_creation.py ... 29_adv_specialists_creation.py] --> D2[python/cfb_model_10_pbp_creation.py];
        D2 --> D3[python/cfb_model_30_train_creation.py ... 34_higher_models_creation.py];
        D3 --> D4[python/cfb_model_60_publish_creation.py];
        D4 --> D5[python/cfb_model_70_reports_creation.py];
    end;
    RAW --> DATA;
```

## What it produces

Per game:
- `cfb/json/raw/{game_id}.json` — ESPN summary (curated allowlist incl. injuries + gameNotes).
- `cfb/json/final/{game_id}.json` — fully enriched (EPA/WPA/QBR plays, advBoxScore) +
  play participants + game rosters + normalized betting + power index (FPI, recent seasons) +
  per-team box extras (derived from the summary). Self-describing (`id`/`season`/`week` echoed).

Standalone datasets, each a flat `cfb/{dataset}/json/{game_id}.json` folder (no season
subdirectories — ESPN game ids are globally unique): `game_rosters`, `play_participants`,
`betting`, `power_index`, `team_box_extra`, plus the `schedules` + `cfb_schedule_master`.

> **Not collected (probe §12.8, 2026-06-03):** ESPN does not expose CFB **officials**
> (neither the summary nor the core officials endpoint returns data) and **propbets**
> 404s for CFB — both dropped. **FPI (`power_index`) and full `event_odds`** only return
> data for recent seasons, so they are season-gated (`EXTRAS_MIN_SEASON = 2015`). The four
> per-team `event_competitor_*` calls are redundant with the summary and derived from it
> (no extra requests). Net ~5 GETs/game.

## Usage

```bash
uv sync
# one season, incremental
# resolve this repo's interpreter once (never `uv run` for a long scrape --
# it re-syncs the env mid-run). CFB_PY overrides.
source scripts/_venv.sh

"$PY" python/espn_cfb_02_schedules_scrape.py -s 2024 -e 2024
"$PY" python/espn_cfb_04_pbp_scrape.py      -s 2024 -e 2024
# full backfill
bash scripts/backfill_cfb.sh 2004
# rebuild final from raw on disk after a pipeline change (offline)
uv run python python/espn_cfb_60_reprocess.py -s 2024 -e 2024 --force
# recruit classes (247). Idempotent: a signed class is immutable, so complete
# years are skipped and only the current cycle fetches. Floor is 2002 --
# ratings collapse before then (2001: 52% rated on page 1, 0% by page 4).
bash scripts/50_scrape_recruits.sh              # current cycle
bash scripts/50_scrape_recruits.sh 2002 2026    # cold backfill
```

### Reprocessing the corpus after a sportsdataverse bump

A sportsdataverse-py lock bump (or a `SCHEMA_REV` bump) moves `PROCESSING_VERSION`, so every
final goes stale. `scripts/reprocess_chain.sh` rebuilds them season by season, each under the
git_pull sweep's lock, and with `--data` then rebuilds and publishes cfbfastR-cfb-data:

```bash
bash scripts/reprocess_chain.sh --data                     # this season, then newest-first to 2004
SEASONS="2011 2010" bash scripts/reprocess_chain.sh --data # resume the seasons it lists as failed
```

Before you start: land every sdv-py PR the run should carry (the stamp includes the sdv-py
commit, so a later bump re-stales everything), bump the lock and `SCHEMA_REV` here and in
cfbfastR-cfb-data, `uv sync` both, check the stamp, and look for other jobs on the locks
(`fuser -v /tmp/git_pull_sdv.lock /tmp/cfbfastR-cfb-data-build.lock`). The script's header has
the full checklist and what it handles: long lock waits, no auto-gc (a background repack once
held the lock 45 minutes), and the 03:40-05:15 ET daily-scrape window.

### Pushing a bulk rebuild

`scripts/chunked_push.sh` commits and pushes a large `final/` rebuild in
season-sized chunks. A single ~20k-file commit produces a pack GitHub refuses
(`bad line length` over HTTP/2, `RPC failed` over HTTP/1.1). `reprocess_cfb.sh`
already commits per season; this restores that shape for an after-the-fact bulk
rebuild — a model retrain that touches every game, say — where the work is
already in the worktree and there is no per-season loop to hang commits off.

```bash
bash scripts/chunked_push.sh
```

Do not run two of these (or any two git jobs) against this repo concurrently.

## Dependencies / local dev

`uv.lock` pins `sportsdataverse>=0.0.52` (the offline-reprocess release — sportsdataverse-py
PR #91) from PyPI, so CI's `uv sync --frozen` works on a clean runner. For local
co-development against an unreleased `sdv-py`, run `uv pip install -e ../../sdv-py` after
`uv sync` (do not add a `[tool.uv.sources]` path source — it would break CI, which has no
sibling checkout).

## Automation

- `scrape_cfb_raw.yml` — cron over the CFB calendar (Aug→Jan) + manual dispatch.
- On push, `cfbfastR_cfb_data_trigger.yml` fires `repository_dispatch` to
  `sportsdataverse/cfbfastR-cfb-data`, which rectangularizes `final/` into release parquet.

Manual recovery drivers (not wired into CI; reach for them around a full rescrape):

- `scripts/push_completed_seasons.sh` — watches the rescrape checkpoint and commits +
  pushes each season the moment it's verified (idempotent via `logs/pushed_seasons.txt`);
  run alongside `rescrape_cfb_full.sh`, or `ONESHOT=1` to push what's ready and exit.
- `scripts/retry_degraded_games.sh` — re-fetches the games the write guard skipped as
  degraded (transient ESPN 5xx); run after the main rescrape finishes (`DRY_RUN=1` lists
  them without fetching).

## Reprocess vs. recreate

- **Reprocess** (here, Python): `raw → final`, offline, gated by `processing_version`. Bump
  `SCHEMA_REV` in `python/_cfb_raw_utils.py` to force stale games to rebuild.
- **Recreate** (the `-data` repo, R): `final → parquet`, cheap reshape.

See `docs/superpowers/specs/2026-06-03-cfbfastR-cfb-raw-consolidation-design.md`.

## Model training suite

Native Python reimplementation of the CFB model training pipeline (cfbfastR reference).
All packages live under `python/` and emit `.ubj` XGBoost boosters compatible with
`sportsdataverse/cfb/models/`.

| Track | Package | Algorithm | Target |
|---|---|---|---|
| T1 | `model_training` | XGBoost `reg:squarederror` / `binary:logistic` | EP / WP-spread / WP-naive / QBR |
| T2 | `model_training/fourth_down` | XGBoost `multi:softprob` (76 classes) | Yards-gained distribution on 3rd/4th downs |
| T3 | `rb_eval` | pygam `LinearGAM(s(0)+s(1))` | xREPA (expected rushing EPA) |
| T4 | `pregame_wp` | XGBoost `XGBRegressor` + five-factors | Pre-game win probability |
| T5 | `cpoe` | XGBoost `binary:logistic` | Completion probability / CPOE |

```bash
# Train a single model (example — T5 CPOE)
uv run python -m cpoe train \
    --input-parquet data/cfb_passes.parquet \
    --output-model models/cp_model.ubj

# Run leave-one-season-out calibration
uv run python -m cpoe loso \
    --input-parquet data/cfb_passes.parquet \
    --output-csv cal/cpoe_loso.csv

# Figures (requires figures dep group)
uv sync --group figures
uv run python -m cpoe figures \
    --results cal/cpoe_loso.csv --output-dir figures/cpoe
```

Optional dependency groups:

| Group | Install | Required by |
|---|---|---|
| `figures` | `uv sync --group figures` | T1/T2/T4/T5 calibration plots (plotnine) |
| `gam` | `uv sync --group gam` | T3 rb_eval training (pygam) |

See `python/model_training/HANDOFF.md` for the sdv-py integration checklist.

## Automation & status

<!-- BEGIN GENERATED: status -->

| workflow | schedule | last run |
|---|---|---|
| [![cfbfastR_cfb_data_trigger.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/cfbfastR_cfb_data_trigger.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/cfbfastR_cfb_data_trigger.yml) | on push / dispatch | 2026-09-01 |
| [![orphan_scripts.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/orphan_scripts.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/orphan_scripts.yml) | on push / dispatch | 2026-09-01 |
| [![scrape_cfb_raw.yml](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/scrape_cfb_raw.yml/badge.svg)](https://github.com/sportsdataverse/cfbfastR-cfb-raw/actions/workflows/scrape_cfb_raw.yml) | on dispatch | 2026-08-29 |

<!-- END GENERATED: status -->

## Repository layout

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
│   ├── rescrape_cfb_full.sh
│   └── retry_degraded_games.sh
├── tests/   # test suite
│   ├── cpoe/
│   ├── fixtures/
│   ├── model_training/
│   ├── pregame_wp/
│   ├── rb_eval/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_betting.py
│   ├── test_live_endpoints.py
│   ├── test_qbr_scrape.py
│   ├── test_refreshers.py
│   ├── test_reprocess.py
│   ├── test_schedules.py
│   ├── test_scrape_cfb_recruits.py
│   ├── test_scrape_espn_recruits.py
│   ├── test_scrape_pbp.py
│   └── … 8 more
└── tools/   # repo-local helper scripts
    └── hooks/
```

<!-- END GENERATED: layout -->

## Reports & explainers

<!-- BEGIN GENERATED: reports -->

| Report | What it is | Last updated |
|---|---|---|
| [ESPN CFB rosters — collection strategy, column union, gotchas](docs/ESPN_ROSTERS.md) | explainer | 2026-08-29 |

<!-- END GENERATED: reports -->

## Consumers

The packages that read what this repo produces:

- **R:** [cfbfastR](https://cfbfastR.sportsdataverse.org) — docs at <https://cfbfastR.sportsdataverse.org>
- **Python:** [`sportsdataverse.cfb`](https://github.com/sportsdataverse/sportsdataverse-py) — docs at <https://py.sportsdataverse.org>

## Stage inventory

Every numbered pipeline stage in `python/` (auto-listed; run subsets with the `scripts/*.sh` drivers by number or name):

- `python/espn_cfb_01_teams_scrape.py`
- `python/espn_cfb_02_schedules_scrape.py`
- `python/espn_cfb_03_team_rosters_scrape.py`
- `python/espn_cfb_04_pbp_scrape.py`
- `python/espn_cfb_05_player_stats_scrape.py`
- `python/espn_cfb_06_team_stats_scrape.py`
- `python/espn_cfb_07_standings_scrape.py`
- `python/espn_cfb_08_qbr_scrape.py`
- `python/espn_cfb_09_power_index_scrape.py`
- `python/espn_cfb_50_recruits_scrape.py`
- `python/espn_cfb_51_player_core_scrape.py`
- `python/espn_cfb_52_espn_recruits_scrape.py`
- `python/espn_cfb_60_reprocess.py`
- `python/espn_cfb_61_reprocess_stale.py`
- `python/espn_cfb_90_preflight_build.py`
- `python/espn_cfb_91_verify_season_fill.py`
- `python/espn_cfb_92_filter_stale.py`

## License

The data in this repository and its releases is licensed under the [Creative Commons Attribution 4.0 International license (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/); see [LICENSE](LICENSE). You may share and adapt SportsDataverse's part of it for any purpose, including commercially, as long as you give credit. Suggested credit: "Data: SportsDataverse (sportsdataverse.org), CC BY 4.0."

The license covers SportsDataverse's rights in the data: how it was collected, cleaned, joined and modeled. It doesn't grant rights a source holds itself, such as league or team names and logos or a provider's own terms, and it doesn't cover betting lines or odds that appear in the data.

How this applies to private research, commercial use and upstream providers' terms: see [DATA-USE.md](https://github.com/sportsdataverse/sportsdataverse-data/blob/main/DATA-USE.md).
