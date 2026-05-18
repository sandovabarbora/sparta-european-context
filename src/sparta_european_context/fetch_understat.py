"""Pull per-match xG + style metrics from Understat for Big-5 leagues.

Why Understat:
    FBref's free + Stathead-trial tiers blank the team-aggregated advanced
    metrics that the brief requires (verified 2026-05-18 — confirmed by
    user's own logged-in browser screenshot). Understat is the only public
    source that exposes xG and high-press indicators (PPDA, deep
    completions) at per-match granularity that we can aggregate to season
    totals ourselves. Coverage is **Big-5 leagues only** — Sparta and
    other non-Big-5 corpus clubs are handled via imputation in Phase 2.

What we pull (one row per team per match, 380 rows × 5 leagues × season):
    xg                       expected goals
    np_xg                    non-penalty expected goals
    np_xg_difference         net non-penalty xG vs the opponent
    expected_points          xG-based expected points
    ppda                     passes per defensive action (low = high press)
    deep_completions         completions in opp box / final third —
                             proxy for progressive passing volume

What we aggregate to (one row per team per season):
    n_matches, total_xg, total_np_xg, total_xga, np_xg_diff,
    xpts_total, xg_per90, np_xg_per90, xga_per90,
    ppda_avg (lower = more press), deep_completions_per90

Output:
    data/processed/team_stats_understat.parquet
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from sparta_european_context.config import (
    PROCESSED_DIR,
    SEASON_CURRENT,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.utils import iter_with_progress, write_parquet

logger = logging.getLogger(__name__)

# Understat coverage is fixed — Big-5 + RFPL (which we don't need).
UNDERSTAT_LEAGUES: tuple[str, ...] = (
    "ENG-Premier League",
    "ESP-La Liga",
    "ITA-Serie A",
    "GER-Bundesliga",
    "FRA-Ligue 1",
)


def fetch_match_stats(
    leagues: Iterable[str] = UNDERSTAT_LEAGUES,
    season: str = SEASON_CURRENT,
) -> pd.DataFrame:
    """Pull team_match_stats for each Understat league.

    Returns the wide per-match frame straight from soccerdata, with both
    home_* and away_* columns. Downstream code reshapes to one-row-per-
    (team, match) before aggregating.
    """
    import soccerdata as sd

    frames: list[pd.DataFrame] = []
    for league in iter_with_progress(leagues, desc="understat", total=len(list(leagues))):
        try:
            us = sd.Understat(leagues=league, seasons=season)
            df = us.read_team_match_stats()
        except Exception as exc:  # noqa: BLE001
            logger.warning("  skip %s: %s", league, exc)
            continue
        df = df.reset_index()
        df["__league"] = league
        df["__season"] = season
        frames.append(df)
        logger.info("  ok %s: %d matches", league, len(df))

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


def reshape_to_per_team_match(wide: pd.DataFrame) -> pd.DataFrame:
    """Convert Understat's home/away wide format to one row per (team, match).

    Understat returns one row per match with home_xg + away_xg + ... columns.
    We split into two rows per match (one per team) with a unified schema:
    (team, opponent, is_home, xg, np_xg, xga, np_xga, ppda, deep_completions,
     points, expected_points, goals, ga).
    """
    if wide.empty:
        return wide

    rows: list[dict] = []
    for rec in wide.to_dict("records"):
        # Home team's row
        rows.append({
            "__league": rec["__league"],
            "__season": rec["__season"],
            "game_id": rec.get("game_id"),
            "date": rec.get("date"),
            "team": rec.get("home_team"),
            "opponent": rec.get("away_team"),
            "is_home": True,
            "goals": rec.get("home_goals"),
            "ga": rec.get("away_goals"),
            "xg": rec.get("home_xg"),
            "np_xg": rec.get("home_np_xg"),
            "xga": rec.get("away_xg"),
            "np_xga": rec.get("away_np_xg"),
            "ppda": rec.get("home_ppda"),
            "deep_completions": rec.get("home_deep_completions"),
            "points": rec.get("home_points"),
            "expected_points": rec.get("home_expected_points"),
        })
        # Away team's row — mirror perspective
        rows.append({
            "__league": rec["__league"],
            "__season": rec["__season"],
            "game_id": rec.get("game_id"),
            "date": rec.get("date"),
            "team": rec.get("away_team"),
            "opponent": rec.get("home_team"),
            "is_home": False,
            "goals": rec.get("away_goals"),
            "ga": rec.get("home_goals"),
            "xg": rec.get("away_xg"),
            "np_xg": rec.get("away_np_xg"),
            "xga": rec.get("home_xg"),
            "np_xga": rec.get("home_np_xg"),
            "ppda": rec.get("away_ppda"),
            "deep_completions": rec.get("away_deep_completions"),
            "points": rec.get("away_points"),
            "expected_points": rec.get("away_expected_points"),
        })
    return pd.DataFrame(rows)


def aggregate_to_season(per_match: pd.DataFrame) -> pd.DataFrame:
    """Aggregate per-team-match rows to one row per (league, season, team).

    Per-90 metrics assume 90 minutes per match — fine for league play, where
    extra time + penalties don't apply. Sums for accumulating metrics
    (xg, deep_completions), means for rate metrics (ppda).
    """
    if per_match.empty:
        return per_match

    g = per_match.groupby(["__league", "__season", "team"], as_index=False)
    agg = g.agg(
        n_matches=("game_id", "nunique"),
        total_xg=("xg", "sum"),
        total_np_xg=("np_xg", "sum"),
        total_xga=("xga", "sum"),
        total_np_xga=("np_xga", "sum"),
        total_goals=("goals", "sum"),
        total_ga=("ga", "sum"),
        total_deep_completions=("deep_completions", "sum"),
        total_points=("points", "sum"),
        total_expected_points=("expected_points", "sum"),
        ppda_avg=("ppda", "mean"),
    )

    per90 = 90.0 / 90.0  # symbolic — per match = per 90 in league play
    agg["xg_per90"] = agg["total_xg"] / agg["n_matches"] * per90
    agg["np_xg_per90"] = agg["total_np_xg"] / agg["n_matches"] * per90
    agg["xga_per90"] = agg["total_xga"] / agg["n_matches"] * per90
    agg["np_xga_per90"] = agg["total_np_xga"] / agg["n_matches"] * per90
    agg["np_xg_diff_per90"] = (agg["total_np_xg"] - agg["total_np_xga"]) / agg["n_matches"]
    agg["deep_completions_per90"] = agg["total_deep_completions"] / agg["n_matches"]
    agg["goals_per90"] = agg["total_goals"] / agg["n_matches"]
    agg["ga_per90"] = agg["total_ga"] / agg["n_matches"]

    agg["__source"] = "understat"
    return agg


def fetch_and_aggregate(
    leagues: Iterable[str] = UNDERSTAT_LEAGUES,
    season: str = SEASON_CURRENT,
) -> pd.DataFrame:
    """Convenience: fetch → reshape → aggregate in one call."""
    wide = fetch_match_stats(leagues=leagues, season=season)
    if wide.empty:
        return wide
    per_match = reshape_to_per_team_match(wide)
    return aggregate_to_season(per_match)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--season", type=str, default=SEASON_CURRENT)
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "team_stats_understat.parquet"),
    )
    parser.add_argument(
        "--keep-per-match", action="store_true",
        help="Also write team_stats_understat_per_match.parquet (raw per-match rows).",
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    wide = fetch_match_stats(season=args.season)
    if wide.empty:
        logger.error("Aborting — empty Understat frame.")
        return 2

    per_match = reshape_to_per_team_match(wide)
    if args.keep_per_match:
        write_parquet(
            per_match, Path(args.out).with_name("team_stats_understat_per_match.parquet")
        )

    season_agg = aggregate_to_season(per_match)
    write_parquet(season_agg, Path(args.out))

    logger.info(
        "Understat season aggregates: %d clubs across %d leagues",
        len(season_agg),
        season_agg["__league"].nunique() if not season_agg.empty else 0,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
