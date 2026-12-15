"""Offline checks of daily_cfb_scraper.sh's season resolution (no scrape).

``--print-season`` parses the arguments, prints the resolved values and exits
before the interpreter, proxy and git steps. ``SDV_SEASON_DATE`` stands in for
today. CFB seasons are named by the year they START (January bowls and the CFP
title game belong to the season before) and roll over on August 1 (UTC),
the same rule as this repo's ``most_recent_cfb_season()`` in
python/cfb_raw_scrape/_cfb_raw_utils.py.
"""

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "daily_cfb_scraper.sh"
BASH = shutil.which("bash")
pytestmark = pytest.mark.skipif(BASH is None, reason="needs bash")

# Today's sdv-data crontab lines (all seven), verbatim: an explicit season must parse unchanged.
CRONTAB_ARGS = ("-s", "2026", "-e", "2026")
DEFAULTS = {"RESCRAPE": "false", "HOLLOW": "false"}
# Inherited values that must not leak into a resolution.
_SCRUB = {"START_YEAR", "END_YEAR", "RESCRAPE", "HOLLOW", "SDV_SEASON_DATE"}


def _run(
    tmp_path: Path, *args: str, today: str | None = None
) -> subprocess.CompletedProcess:
    """Run the driver in an empty directory with no interpreter and no credentials.

    If --print-season ever stopped exiting early, the run would fail on the
    missing interpreter instead of scraping, and the directory would not stay
    empty.
    """
    env = {k: v for k, v in os.environ.items() if k not in _SCRUB}
    env.update(
        HOME=str(tmp_path),
        CFB_PY=str(tmp_path / "no-such-python"),
        SDV_ROTATE_LOGS=str(tmp_path / "no-such-rotate"),
    )
    if today is not None:
        env["SDV_SEASON_DATE"] = today
    return subprocess.run(
        [BASH, str(SCRIPT), *args],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def _resolve(tmp_path: Path, *args: str, today: str | None = None) -> dict[str, str]:
    out = _run(tmp_path, "--print-season", *args, today=today)
    assert out.returncode == 0, out.stderr
    assert out.stderr == ""
    assert not any(tmp_path.iterdir()), (
        "--print-season must not touch the working directory"
    )
    return dict(line.split("=", 1) for line in out.stdout.split())


@pytest.mark.parametrize(
    ("today", "season"),
    [
        ("2026-01-12", "2025"),
        ("2026-02-01", "2025"),
        ("2026-07-31", "2025"),
        ("2026-08-01", "2026"),
        ("2026-08-29", "2026"),
        ("2026-09-05", "2026"),
        ("2026-11-07", "2026"),
        ("2026-12-31", "2026"),
        ("2027-01-11", "2026"),
        ("2027-07-31", "2026"),
        ("2027-08-01", "2027"),
        ("2028-02-29", "2027"),
    ],
)
def test_default_season_boundaries(tmp_path: Path, today: str, season: str) -> None:
    got = _resolve(tmp_path, today=today)
    assert got == {"START_YEAR": season, "END_YEAR": season, **DEFAULTS}


def test_crontab_args_parse_unchanged(tmp_path: Path) -> None:
    # Pin today a season past the explicit one: the flags must still win.
    got = _resolve(tmp_path, *CRONTAB_ARGS, today="2027-09-01")
    assert got == {
        "START_YEAR": "2026",
        "END_YEAR": "2026",
        "RESCRAPE": "false",
        "HOLLOW": "false",
    }


def test_explicit_season_skips_the_date_entirely(tmp_path: Path) -> None:
    got = _resolve(tmp_path, *CRONTAB_ARGS, today="not-a-date")
    assert got == {
        "START_YEAR": "2026",
        "END_YEAR": "2026",
        "RESCRAPE": "false",
        "HOLLOW": "false",
    }


def test_print_season_flag_position_does_not_matter(tmp_path: Path) -> None:
    out = _run(tmp_path, *CRONTAB_ARGS, "--print-season", today="2027-09-01")
    assert out.returncode == 0, out.stderr
    assert dict(line.split("=", 1) for line in out.stdout.split()) == {
        "START_YEAR": "2026",
        "END_YEAR": "2026",
        "RESCRAPE": "false",
        "HOLLOW": "false",
    }
    assert not any(tmp_path.iterdir())


def test_explicit_range_is_kept(tmp_path: Path) -> None:
    got = _resolve(tmp_path, "-s", "2020", "-e", "2022", today="2026-11-01")
    assert (got["START_YEAR"], got["END_YEAR"]) == ("2020", "2022")


def test_one_end_alone_sets_both(tmp_path: Path) -> None:
    assert _resolve(tmp_path, "-s", "2021", today="2026-11-01")["END_YEAR"] == "2021"
    assert _resolve(tmp_path, "-e", "2021", today="2026-11-01")["START_YEAR"] == "2021"


def test_rescrape_flag_alone_keeps_default_season(tmp_path: Path) -> None:
    got = _resolve(tmp_path, "-r", "true", today="2026-11-01")
    assert got == {
        "START_YEAR": "2026",
        "END_YEAR": "2026",
        **DEFAULTS,
        "RESCRAPE": "true",
    }


def test_all_flags_are_still_parsed(tmp_path: Path) -> None:
    got = _resolve(
        tmp_path,
        "-s",
        "2020",
        "-e",
        "2022",
        "-r",
        "true",
        "-h",
        "true",
        today="2026-11-01",
    )
    assert got == {
        "START_YEAR": "2020",
        "END_YEAR": "2022",
        "RESCRAPE": "true",
        "HOLLOW": "true",
    }


def _repo_helper():
    """This repo's own most_recent_cfb_season(), which scrape_cfb_raw.yml uses."""
    import importlib.util

    path = REPO / "python" / "cfb_raw_scrape" / "_cfb_raw_utils.py"
    spec = importlib.util.spec_from_file_location("_cfb_raw_utils_season", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.most_recent_cfb_season


def test_matches_the_repo_python_helper_every_month(tmp_path: Path) -> None:
    from datetime import UTC, datetime

    helper = _repo_helper()
    for year in (2026, 2027, 2028):
        for month in range(1, 13):
            for day in (1, 14, 15, 28):
                today = f"{year}-{month:02d}-{day:02d}"
                want = str(helper(datetime(year, month, day, 12, tzinfo=UTC)))
                assert _resolve(tmp_path, today=today)["START_YEAR"] == want, today


def test_real_clock_gives_a_year(tmp_path: Path) -> None:
    assert re.fullmatch(r"\d{4}", _resolve(tmp_path)["START_YEAR"])


@pytest.mark.parametrize(
    "bad",
    ["2026-13-01", "2026/10/01", "26-10-01", "2026-10-1", "2026-10-00", "2026-10-32"],
)
def test_bad_season_date_fails_loudly(tmp_path: Path, bad: str) -> None:
    out = _run(tmp_path, "--print-season", today=bad)
    assert out.returncode == 2
    assert "YYYY-MM-DD" in out.stderr
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "args",
    [
        ("--print-season=true",),
        ("-x",),
        ("-s",),
        ("--season", "2027"),
        ("2027",),
        ("-s", "2027", "2027"),
        ("—print-season",),
        ("-s", "-x"),
        ("-s", "2027", "-e", "-r", "true"),
        ("-s", "27"),
        ("-r", "-s", "2027"),
        ("-r", "-h"),
    ],
)
def test_unknown_or_malformed_option_stops_before_any_work(
    tmp_path: Path, args: tuple[str, ...]
) -> None:
    out = _run(tmp_path, *args, today="2026-11-01")
    assert out.returncode == 2
    assert "usage:" in out.stderr
    assert not any(tmp_path.iterdir()), "a bad option must not reach the scrape"
