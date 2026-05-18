"""Canary smoke test for FBref scraping via soccerdata.

Why this exists:
    The Atlas/Scout pipelines downstream make ~150+ FBref calls. If a custom
    league config is broken, we want to find out in *seconds*, not after a
    multi-hour scrape silently writes empty parquet files. This module makes
    one minimal call per (league, stat_type) and reports a colour-coded
    diagnostic matrix.

Usage:
    uv run python -m sparta_european_context.smoke
    uv run python -m sparta_european_context.smoke --leagues "CZE-Czech First League"
    uv run python -m sparta_european_context.smoke --no-team --players

Failure modes covered:
    - League name not in soccerdata's resolved dict
    - FBref URL slug doesn't return a parseable page
    - Stat type unavailable for this competition (common for cup formats)
    - Rate-limit / 429 response (tenacity retries handle transient ones)
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Literal

import yaml

from sparta_european_context.auth import authenticate_reader
from sparta_european_context.config import (
    CONFIG_DIR,
    SEASON_CURRENT,
    configure_logging,
    ensure_dirs,
    set_seeds,
)

logger = logging.getLogger(__name__)

# Stat types we will eventually need (per brief §3.1). For the smoke we hit
# only "standard" — enough to confirm a league is scrapeable. The full
# fetch_teams.py walks all of these.
TEAM_STAT_TYPES_FULL: tuple[str, ...] = (
    "standard", "shooting", "passing", "passing_types", "defense", "possession",
)
SMOKE_STAT_TYPE: str = "standard"


# ---------------------------------------------------------------------------
# Result accumulator
# ---------------------------------------------------------------------------


@dataclass
class SmokeResult:
    """Per-(league, stat_type) outcome."""

    league: str
    stat_type: str
    ok: bool
    rows: int = 0
    error: str = ""

    @property
    def symbol(self) -> str:
        return "OK" if self.ok else "FAIL"


@dataclass
class SmokeReport:
    """Aggregated smoke results, formatted for terminal output."""

    results: list[SmokeResult] = field(default_factory=list)

    def add(self, result: SmokeResult) -> None:
        self.results.append(result)

    def pretty(self) -> str:
        if not self.results:
            return "(no smoke results — nothing was tested)"
        width = max(len(r.league) for r in self.results)
        lines = ["", f"{'League'.ljust(width)} | stat_type      | result | rows"]
        lines.append("-" * (width + 40))
        for r in self.results:
            lines.append(
                f"{r.league.ljust(width)} | "
                f"{r.stat_type.ljust(14)} | "
                f"{r.symbol.ljust(6)} | "
                f"{r.rows if r.ok else r.error[:60]}"
            )
        passed = sum(1 for r in self.results if r.ok)
        lines.append("-" * (width + 40))
        lines.append(f"Total: {passed}/{len(self.results)} succeeded")
        return "\n".join(lines)

    @property
    def all_passed(self) -> bool:
        return all(r.ok for r in self.results)


# ---------------------------------------------------------------------------
# Smoke logic
# ---------------------------------------------------------------------------


def _load_corpus_leagues() -> list[str]:
    """Collect unique league keys referenced by config/corpus_clubs.yaml."""
    path = CONFIG_DIR / "corpus_clubs.yaml"
    with path.open(encoding="utf-8") as fh:
        corpus = yaml.safe_load(fh)
    leagues = sorted({club["league"] for club in corpus["clubs"]})
    logger.info("Found %d distinct leagues in corpus_clubs.yaml", len(leagues))
    return leagues


def _load_scout_leagues() -> list[str]:
    path = CONFIG_DIR / "scout_leagues.yaml"
    with path.open(encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return [lg["key"] for lg in data["leagues"]]


def smoke_team(
    leagues: Iterable[str],
    season: str = SEASON_CURRENT,
    stat_type: str = SMOKE_STAT_TYPE,
) -> SmokeReport:
    """One read_team_season_stats(stat_type) call per league."""
    import soccerdata as sd

    report = SmokeReport()
    for league in leagues:
        logger.info("smoke[team]  %s  season=%s  stat=%s", league, season, stat_type)
        try:
            fbref = sd.FBref(leagues=league, seasons=season, no_cache=False)
            authenticate_reader(fbref)
            df = fbref.read_team_season_stats(stat_type=stat_type)
            report.add(SmokeResult(league=league, stat_type=stat_type, ok=True, rows=len(df)))
        except Exception as exc:  # noqa: BLE001
            report.add(
                SmokeResult(
                    league=league,
                    stat_type=stat_type,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            logger.warning("  failed: %s", exc)
    return report


def smoke_player(
    leagues: Iterable[str],
    season: str = SEASON_CURRENT,
    stat_type: str = SMOKE_STAT_TYPE,
) -> SmokeReport:
    """One read_player_season_stats(stat_type) call per league."""
    import soccerdata as sd

    report = SmokeReport()
    for league in leagues:
        logger.info("smoke[player] %s  season=%s  stat=%s", league, season, stat_type)
        try:
            fbref = sd.FBref(leagues=league, seasons=season, no_cache=False)
            authenticate_reader(fbref)
            df = fbref.read_player_season_stats(stat_type=stat_type)
            report.add(SmokeResult(league=league, stat_type=stat_type, ok=True, rows=len(df)))
        except Exception as exc:  # noqa: BLE001
            report.add(
                SmokeResult(
                    league=league,
                    stat_type=stat_type,
                    ok=False,
                    error=f"{type(exc).__name__}: {exc}",
                )
            )
            logger.warning("  failed: %s", exc)
    return report


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--leagues",
        type=str,
        default=None,
        help="Comma-separated league keys to test (default: union of corpus + scout)",
    )
    parser.add_argument(
        "--season", type=str, default=SEASON_CURRENT,
        help=f"Season code (default: {SEASON_CURRENT})",
    )
    parser.add_argument("--team", dest="team", action="store_true", default=True)
    parser.add_argument("--no-team", dest="team", action="store_false")
    parser.add_argument("--players", dest="players", action="store_true", default=False)
    parser.add_argument(
        "--stat-type", type=str, default=SMOKE_STAT_TYPE,
        help=f"Stat type for the canary call (default: {SMOKE_STAT_TYPE})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    configure_logging()
    ensure_dirs()
    set_seeds()

    if args.leagues:
        leagues = [s.strip() for s in args.leagues.split(",") if s.strip()]
    else:
        leagues = sorted(set(_load_corpus_leagues()) | set(_load_scout_leagues()))

    logger.info("Running canary against %d league(s)", len(leagues))

    overall_ok = True

    if args.team:
        report = smoke_team(leagues, season=args.season, stat_type=args.stat_type)
        print("\n=== TEAM SMOKE ===")
        print(report.pretty())
        overall_ok = overall_ok and report.all_passed

    if args.players:
        report = smoke_player(leagues, season=args.season, stat_type=args.stat_type)
        print("\n=== PLAYER SMOKE ===")
        print(report.pretty())
        overall_ok = overall_ok and report.all_passed

    return 0 if overall_ok else 2


if __name__ == "__main__":
    sys.exit(main())
