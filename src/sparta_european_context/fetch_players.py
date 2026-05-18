"""Phase 1 — pull player season stats for the Scout corpus.

Same shape as fetch_teams.py, but at player granularity and across the
peer-tier leagues listed in config/scout_leagues.yaml.

Expected scale (per brief §5.3):
    ~10 leagues × 5 stat types × 1 season = 50 FBref calls
    yielding ~3000-6000 player-rows before age/value/minutes filtering.

Output:
    data/processed/players_fbref.parquet
        long format: one row per (league, season, player, stat_type, metrics...)
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import yaml
from tenacity import retry, stop_after_attempt, wait_exponential

from sparta_european_context.auth import authenticate_reader
from sparta_european_context.fetch_teams import _flatten_columns
from sparta_european_context.config import (
    CONFIG_DIR,
    PROCESSED_DIR,
    SEASON_CURRENT,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.utils import iter_with_progress, write_parquet

logger = logging.getLogger(__name__)

# Stat types needed for Scout similarity. Player-level FBref tables include
# possession, passing, defense, shooting, plus the standard summary.
PLAYER_STAT_TYPES: tuple[str, ...] = (
    "standard",
    "shooting",
    "passing",
    "defense",
    "possession",
)


@dataclass(frozen=True)
class ScoutLeague:
    key: str
    country: str
    reliability: str


def load_scout_leagues(path: Path | None = None) -> list[ScoutLeague]:
    """Parse config/scout_leagues.yaml."""
    path = path or (CONFIG_DIR / "scout_leagues.yaml")
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    leagues = [ScoutLeague(**lg) for lg in raw["leagues"]]
    logger.info("Loaded %d scout leagues from %s", len(leagues), path)
    return leagues


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=4, min=4, max=60),
)
def _read_player_one(fbref, stat_type: str) -> pd.DataFrame:
    """Single FBref call with retry on transient failures."""
    return fbref.read_player_season_stats(stat_type=stat_type)


def fetch_player_stats_for_league(
    league: str,
    season: str = SEASON_CURRENT,
    stat_types: Iterable[str] = PLAYER_STAT_TYPES,
) -> list[pd.DataFrame]:
    """Pull every stat_type for one league/season at player level."""
    import soccerdata as sd

    frames: list[pd.DataFrame] = []
    try:
        fbref = sd.FBref(leagues=league, seasons=season, no_cache=False)
        authenticate_reader(fbref)
    except Exception as exc:  # noqa: BLE001
        logger.error("Could not init FBref(%s, %s): %s", league, season, exc)
        return frames

    for stat_type in stat_types:
        try:
            df = _read_player_one(fbref, stat_type=stat_type)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "  skip [%s | %s | players/%s]: %s", league, season, stat_type, exc
            )
            continue

        df = df.reset_index()
        df = _flatten_columns(df)
        df["__league"] = league
        df["__season"] = season
        df["__stat_type"] = stat_type
        frames.append(df)
        logger.info(
            "  ok   [%s | %s | players/%s]: %d rows",
            league, season, stat_type, len(df),
        )
    return frames


def fetch_all_players(
    leagues: list[ScoutLeague] | None = None,
    season: str = SEASON_CURRENT,
    stat_types: Iterable[str] = PLAYER_STAT_TYPES,
    skip_reliability: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Top-level driver across all Scout leagues.

    Args:
        leagues: Override the league list. Defaults to scout_leagues.yaml.
        season: Single season code (Scout doesn't need trajectory).
        stat_types: Which FBref stat types to pull.
        skip_reliability: Tuple of reliability tags to skip ("low" common
            choice for the first run to keep iteration fast).
    """
    leagues = leagues or load_scout_leagues()
    if skip_reliability:
        leagues = [lg for lg in leagues if lg.reliability not in skip_reliability]
        logger.info("After skip_reliability=%s: %d leagues remain", skip_reliability, len(leagues))

    all_frames: list[pd.DataFrame] = []
    for lg in iter_with_progress(leagues, desc="scout-leagues", total=len(leagues)):
        all_frames.extend(
            fetch_player_stats_for_league(lg.key, season=season, stat_types=stat_types)
        )

    if not all_frames:
        logger.error("No player frames returned.")
        return pd.DataFrame()

    combined = pd.concat(all_frames, ignore_index=True, sort=False)
    logger.info(
        "Combined player frame: %d rows × %d cols",
        len(combined),
        len(combined.columns),
    )
    return combined


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--season", type=str, default=SEASON_CURRENT,
        help=f"Season code (default: {SEASON_CURRENT})",
    )
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "players_fbref.parquet"),
    )
    parser.add_argument(
        "--skip-low-reliability", action="store_true",
        help="Skip leagues tagged reliability=low (faster first pass).",
    )
    args = parser.parse_args(argv)

    configure_logging(log_file=PROCESSED_DIR.parent.parent / "logs" / "fetch_players.log")
    ensure_dirs()
    set_seeds()

    skip = ("low",) if args.skip_low_reliability else ()
    df = fetch_all_players(season=args.season, skip_reliability=skip)
    if df.empty:
        logger.error("Aborting — no player data fetched.")
        return 2
    write_parquet(df, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
