"""Phase 1 — pull team season stats for the Atlas corpus.

For each league referenced in config/corpus_clubs.yaml, fetch 6 stat types
across 2024/25 (and 2025/26 if SEASONS_FOR_TRAJECTORY is enabled). soccerdata
caches under ~/soccerdata/, so a re-run after a partial failure does not
re-pay the FBref tax.

Output:
    data/processed/team_stats_raw.parquet
        long format: one row per (league, season, club, stat_type, metric)

Caveats:
    - We intentionally do NOT compute per-90 here — that's atlas_features.py.
    - We keep the raw FBref column names verbatim so the analyst can audit.
    - Missing leagues are logged and skipped, not fatal — Phase 2 will warn
      again about any club whose data didn't land.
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
from sparta_european_context.config import (
    CONFIG_DIR,
    PROCESSED_DIR,
    SEASONS_FOR_ATLAS,
    SEASONS_FOR_TRAJECTORY,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.utils import (
    iter_with_progress,
    normalize_club,
    write_parquet,
)

logger = logging.getLogger(__name__)

# soccerdata 1.9.0's read_team_season_stats supports only these five.
# The brief's originally-spec'd `passing` / `passing_types` / `defense` /
# `possession` are NOT exposed here AND are blanked on the corresponding
# FBref pages for free + Stathead-trial users (verified 2026-05-18).
# Advanced metrics come from Understat (Big-5) via fetch_understat.py.
TEAM_STAT_TYPES: tuple[str, ...] = (
    "standard",       # possession %, goals, assists, basic per-90s
    "shooting",       # shots, SoT, SoT%, G/Sh — but NOT xG (Pro-only)
    "keeper",         # GK saves, clean sheets — used for opponent stats
    "playing_time",   # lineups, sub patterns
    "misc",           # fouls, cards, recoveries, aerials won
)


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CorpusClub:
    """Single corpus entry — frozen so it's hashable in sets/dicts."""

    display_name: str
    fbref_name: str
    clubelo_name: str
    league: str
    cohort: str
    country: str

    @property
    def fbref_key(self) -> str:
        """Normalized form used for joining FBref output to our corpus."""
        return normalize_club(self.fbref_name)


def load_corpus(path: Path | None = None) -> list[CorpusClub]:
    """Parse config/corpus_clubs.yaml into typed records."""
    path = path or (CONFIG_DIR / "corpus_clubs.yaml")
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    clubs = [CorpusClub(**c) for c in raw["clubs"]]
    logger.info("Loaded %d corpus clubs from %s", len(clubs), path)
    return clubs


def leagues_in_corpus(clubs: Iterable[CorpusClub]) -> list[str]:
    return sorted({c.league for c in clubs})


# ---------------------------------------------------------------------------
# Fetch logic
# ---------------------------------------------------------------------------


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=4, min=4, max=60),
)
def _read_one(fbref, stat_type: str) -> pd.DataFrame:
    """Single FBref call with bounded exponential retry on transient failures.

    soccerdata raises generic Exception on rate-limit; we retry up to 3x
    with 4s, 16s, 60s waits. After that we surface to the caller, which
    logs and continues to the next stat type.
    """
    return fbref.read_team_season_stats(stat_type=stat_type)


def fetch_team_stats_for_league(
    league: str,
    seasons: Iterable[str],
    stat_types: Iterable[str] = TEAM_STAT_TYPES,
) -> list[pd.DataFrame]:
    """Pull every stat_type for one league across seasons.

    Returns a list of long-format frames, one per (season, stat_type).
    Empty list if every call failed.
    """
    import soccerdata as sd

    frames: list[pd.DataFrame] = []
    for season in seasons:
        try:
            fbref = sd.FBref(leagues=league, seasons=season, no_cache=False)
            authenticate_reader(fbref)
        except Exception as exc:  # noqa: BLE001
            logger.error("Could not init FBref(%s, %s): %s", league, season, exc)
            continue

        for stat_type in stat_types:
            try:
                df = _read_one(fbref, stat_type=stat_type)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "  skip [%s | %s | %s]: %s", league, season, stat_type, exc
                )
                continue

            df = df.reset_index()
            df = _flatten_columns(df)
            df["__league"] = league
            df["__season"] = season
            df["__stat_type"] = stat_type
            frames.append(df)
            logger.info(
                "  ok   [%s | %s | %s]: %d rows", league, season, stat_type, len(df)
            )
    return frames


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse soccerdata's MultiIndex (group, metric) cols to flat names.

    Parquet can't store tuple column labels — pandas would coerce them to
    their repr string, breaking downstream lookups.

    Strategy: join all non-empty parts with underscore (e.g. 'Performance_Gls').
    For meta cols promoted from the index, the tail part is empty so we get
    just the leading name ('team', 'league', 'season'). Duplicates are
    suffixed _2, _3, … to keep concat happy.
    """
    if not isinstance(df.columns, pd.MultiIndex):
        return df
    new_cols: list[str] = []
    seen: dict[str, int] = {}
    for c in df.columns:
        parts = [str(p).strip() for p in c if p is not None and str(p).strip()]
        name = "_".join(parts) if parts else "unnamed"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        new_cols.append(name)
    df = df.copy()
    df.columns = new_cols
    return df


def fetch_all(
    clubs: list[CorpusClub] | None = None,
    seasons: Iterable[str] = SEASONS_FOR_ATLAS,
    stat_types: Iterable[str] = TEAM_STAT_TYPES,
) -> pd.DataFrame:
    """Top-level driver. Returns a long-format DataFrame across all calls.

    The returned frame is the union of FBref outputs with three meta columns
    prefixed by ``__`` (league, season, stat_type). Downstream code pivots
    or melts as needed; we keep the raw shape to preserve column provenance.
    """
    clubs = clubs or load_corpus()
    leagues = leagues_in_corpus(clubs)
    logger.info(
        "Fetching team stats: %d leagues × %d seasons × %d stat_types",
        len(leagues),
        len(list(seasons)),
        len(list(stat_types)),
    )

    all_frames: list[pd.DataFrame] = []
    for league in iter_with_progress(leagues, desc="leagues", total=len(leagues)):
        all_frames.extend(fetch_team_stats_for_league(league, seasons, stat_types))

    if not all_frames:
        logger.error("No frames returned — every fetch failed.")
        return pd.DataFrame()

    # Concat sloppily — schemas vary by stat_type; that's fine, we keep raw.
    combined = pd.concat(all_frames, ignore_index=True, sort=False)
    logger.info(
        "Combined frame: %d rows × %d cols (mixed schema by stat_type)",
        len(combined),
        len(combined.columns),
    )
    return combined


def annotate_with_corpus(df: pd.DataFrame, clubs: list[CorpusClub]) -> pd.DataFrame:
    """Tag rows whose club matches our corpus by normalized name.

    Adds columns:
        __in_corpus       bool
        __display_name    canonical name for the report
        __cohort          cl_league_phase | el_top | peer_tier | czech_reference

    The FBref "team" column is found case-insensitively. Mismatches are not
    fatal — they are logged once and the row is kept with __in_corpus=False
    so the analyst can audit.
    """
    if df.empty:
        return df

    # After _flatten_columns, the team column is just the string "team"
    # (or possibly "Squad"/"team_name" if FBref ever renames).
    team_col = next(
        (c for c in df.columns if str(c).lower() in ("team", "squad", "team_name")),
        None,
    )
    if team_col is None:
        logger.error("Could not find a 'team' column in FBref output — got %s",
                     list(df.columns)[:10])
        df["__in_corpus"] = False
        return df

    by_key = {c.fbref_key: c for c in clubs}
    df["__team_key"] = df[team_col].astype(str).map(normalize_club)
    df["__in_corpus"] = df["__team_key"].isin(by_key)
    df["__display_name"] = df["__team_key"].map(
        lambda k: by_key[k].display_name if k in by_key else None
    )
    df["__cohort"] = df["__team_key"].map(
        lambda k: by_key[k].cohort if k in by_key else None
    )

    matched = int(df["__in_corpus"].sum())
    distinct_matched = df.loc[df["__in_corpus"], "__display_name"].nunique()
    distinct_total = df[team_col].nunique()
    logger.info(
        "Corpus match: %d rows / %d clubs matched (out of %d distinct teams in FBref output)",
        matched, distinct_matched, distinct_total,
    )

    # Report unmatched corpus clubs so the YAML can be fixed.
    matched_keys = set(df.loc[df["__in_corpus"], "__team_key"].unique())
    unmatched_clubs = [c.display_name for c in clubs if c.fbref_key not in matched_keys]
    if unmatched_clubs:
        logger.warning(
            "Corpus clubs NOT found in FBref output (likely fbref_name mismatch): %s",
            ", ".join(unmatched_clubs[:10]) + (" ..." if len(unmatched_clubs) > 10 else ""),
        )
    return df


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--trajectory",
        action="store_true",
        help="Also fetch 2025/26 partial season for trajectory analysis.",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROCESSED_DIR / "team_stats_raw.parquet"),
        help="Output parquet path.",
    )
    args = parser.parse_args(argv)

    configure_logging(log_file=PROCESSED_DIR.parent.parent / "logs" / "fetch_teams.log")
    ensure_dirs()
    set_seeds()

    clubs = load_corpus()
    seasons = SEASONS_FOR_TRAJECTORY if args.trajectory else SEASONS_FOR_ATLAS
    logger.info("Seasons: %s", list(seasons))

    combined = fetch_all(clubs=clubs, seasons=seasons)
    if combined.empty:
        logger.error("Aborting — no data fetched.")
        return 2

    annotated = annotate_with_corpus(combined, clubs)
    write_parquet(annotated, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
