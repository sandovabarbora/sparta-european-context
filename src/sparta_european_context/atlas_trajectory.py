"""Phase 2 — season-to-season movement on the Atlas (24/25 → 25/26).

Per brief §4.6: re-run features for partial 2025/26 data on a tracked
subset of clubs (Sparta + Slavia + Plzeň + 5 peers), project them onto
the SAME PCA basis fitted on 24/25, and emit start→end coordinate pairs.

This is the most editorial output in the report — small sample of
matches per club ⇒ wide positional uncertainty. Marked "directional, not
definitive" in the rendered text.

Output:
    data/processed/atlas_trajectory.parquet
        per (team, league): pca_x_start, pca_y_start, pca_x_end, pca_y_end,
        n_matches_start, n_matches_end, delta_pc1, delta_pc2, movement_norm
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sparta_european_context.atlas_features import ALL_METRICS, build_features
from sparta_european_context.atlas_reduce import fit_pca
from sparta_european_context.config import (
    PROCESSED_DIR,
    SEASON_CURRENT,
    SEASON_NEXT,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)

# Clubs we track for trajectory. Per brief: Sparta + Slavia + Plzeň + 5
# peer-tier comparators that share style space with the Czech contingent.
TRACKED_DISPLAY_NAMES: tuple[str, ...] = (
    "Sparta Praha", "Slavia Praha", "Viktoria Plzeň",
    "Red Bull Salzburg", "Sturm Graz", "Dinamo Zagreb",
    "PAOK", "Ferencváros",
)

# Minimum matches per club in the partial 25/26 season to include in
# trajectory. Below this we emit a warning and skip — too noisy.
MIN_MATCHES_NEW_SEASON: int = 12


def project_onto_pca(
    new_features: pd.DataFrame,
    pca_loadings: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
) -> pd.DataFrame:
    """Project z-scored rows onto a PCA basis fitted on a reference season.

    We don't refit PCA — that would change the axis definition between
    seasons. The whole point of trajectory is "same axes, where did clubs
    move on them".
    """
    z_cols = [f"{m}_z" for m in metrics]
    valid = new_features[z_cols].notna().all(axis=1)
    X = new_features.loc[valid, z_cols].values

    components = pca_loadings.loc[list(metrics), ["pc1", "pc2"]].values  # shape (8, 2)
    proj = X @ components

    out = new_features.loc[valid, [
        c for c in ("team", "display_name", "league", "season", "n_matches") if c in new_features.columns
    ]].copy()
    out["pca_x"] = proj[:, 0]
    out["pca_y"] = proj[:, 1]
    return out


def build_trajectory(
    team_stats_long: pd.DataFrame,
    understat: pd.DataFrame,
    season_start: str = SEASON_CURRENT,
    season_end: str = SEASON_NEXT,
    tracked: tuple[str, ...] = TRACKED_DISPLAY_NAMES,
) -> pd.DataFrame:
    """End-to-end: features both seasons → PCA on start → project end → arrows.

    Returns empty frame if season_end data isn't available; trajectory is
    optional per brief.
    """
    start_long = team_stats_long[team_stats_long["__season"] == season_start]
    end_long = team_stats_long[team_stats_long["__season"] == season_end]

    if end_long.empty:
        logger.warning(
            "No data for season %s in team_stats — trajectory skipped", season_end
        )
        return pd.DataFrame()

    # Build features for both seasons, separately
    start_us = understat[understat["__season"] == season_start] if not understat.empty else pd.DataFrame()
    end_us = understat[understat["__season"] == season_end] if not understat.empty else pd.DataFrame()

    start_features = build_features(start_long, start_us).features
    end_features = build_features(end_long, end_us).features

    # Fit PCA on the START season — those are the axes the report defines
    start_coords, loadings = fit_pca(start_features)
    start_with_coords = start_features.loc[start_coords.index].copy()
    start_with_coords["pca_x"] = start_coords["pca_x"].values
    start_with_coords["pca_y"] = start_coords["pca_y"].values

    end_projected = project_onto_pca(end_features, loadings)

    # Filter to tracked subset (by display_name)
    tracked_set = set(tracked)
    s = start_with_coords[start_with_coords["display_name"].isin(tracked_set)]
    e = end_projected[end_projected["display_name"].isin(tracked_set)]

    # Sample-size guard for 25/26
    n_col = "n_matches" if "n_matches" in e.columns else None
    if n_col:
        too_small = e[n_col] < MIN_MATCHES_NEW_SEASON
        if too_small.any():
            logger.warning(
                "%d clubs have <%d matches in %s — dropping from trajectory",
                int(too_small.sum()), MIN_MATCHES_NEW_SEASON, season_end,
            )
            e = e[~too_small]

    merged = s.merge(
        e[["display_name", "pca_x", "pca_y"] + ([n_col] if n_col else [])],
        on="display_name",
        suffixes=("_start", "_end"),
    )
    merged["delta_pc1"] = merged["pca_x_end"] - merged["pca_x_start"]
    merged["delta_pc2"] = merged["pca_y_end"] - merged["pca_y_start"]
    merged["movement_norm"] = np.sqrt(merged["delta_pc1"] ** 2 + merged["delta_pc2"] ** 2)

    keep = [
        "display_name", "league", "cohort",
        "pca_x_start", "pca_y_start", "pca_x_end", "pca_y_end",
        "delta_pc1", "delta_pc2", "movement_norm",
    ] + ([n_col] if n_col else [])
    keep = [c for c in keep if c in merged.columns]
    out = merged[keep].sort_values("movement_norm", ascending=False).reset_index(drop=True)

    logger.info("Trajectory: %d tracked clubs with paired start+end coords", len(out))
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fbref", type=str,
        default=str(PROCESSED_DIR / "team_stats_raw.parquet"),
    )
    parser.add_argument(
        "--understat", type=str,
        default=str(PROCESSED_DIR / "team_stats_understat.parquet"),
    )
    parser.add_argument("--season-start", type=str, default=SEASON_CURRENT)
    parser.add_argument("--season-end", type=str, default=SEASON_NEXT)
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "atlas_trajectory.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    fbref = pd.read_parquet(args.fbref)
    understat = pd.read_parquet(args.understat) if Path(args.understat).exists() else pd.DataFrame()

    df = build_trajectory(
        fbref, understat,
        season_start=args.season_start,
        season_end=args.season_end,
    )
    if df.empty:
        logger.warning("Trajectory empty — likely insufficient %s data", args.season_end)
        return 0
    write_parquet(df, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
