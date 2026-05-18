"""Phase 2 orchestrator: features → reduce → cluster → trajectory.

This is what ``make atlas`` runs. Each sub-step has its own CLI; this
module just sequences them. Designed to be cheap to re-run after small
tweaks (everything reads/writes parquet).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

from sparta_european_context.atlas_cluster import cluster_and_neighbors
from sparta_european_context.atlas_features import build_features, check_correlations
from sparta_european_context.atlas_reduce import reduce_all
from sparta_european_context.atlas_trajectory import build_trajectory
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


def run_atlas(
    fbref_path: Path,
    understat_path: Path,
    out_dir: Path = PROCESSED_DIR,
    trajectory: bool = True,
    season_start: str = SEASON_CURRENT,
    season_end: str = SEASON_NEXT,
) -> dict[str, Path]:
    """Drive the full Phase 2 pipeline. Returns dict of written paths."""
    fbref = pd.read_parquet(fbref_path)
    understat = pd.read_parquet(understat_path) if understat_path.exists() else pd.DataFrame()

    # 1. Features + imputation (current-season slice only for the static map)
    current_fbref = fbref[fbref["__season"] == season_start]
    current_us = understat[understat["__season"] == season_start] if not understat.empty else pd.DataFrame()
    result = build_features(current_fbref, current_us)
    feat_path = out_dir / "atlas_team_features.parquet"
    write_parquet(result.features, feat_path)

    metrics_path = out_dir / "atlas_imputer_metrics.json"
    metrics_path.write_text(
        json.dumps(result.imputer_metrics, indent=2, default=float), encoding="utf-8"
    )
    logger.info("Imputer metrics → %s", metrics_path)

    # 1b. Sanity check correlations per brief §4.3
    offenders = check_correlations(result.features)
    if offenders:
        logger.warning("Highly correlated metric pairs (|r|>0.85):")
        for a, b, r in offenders:
            logger.warning("  %s ~ %s : r=%.3f", a, b, r)

    # 2. Reduce
    coords, loadings = reduce_all(result.features)
    coords_path = out_dir / "atlas_coords.parquet"
    loadings_path = out_dir / "atlas_pca_loadings.parquet"
    write_parquet(coords, coords_path)
    write_parquet(
        loadings.reset_index().rename(columns={"index": "metric"}),
        loadings_path,
    )

    # 3. Cluster + neighbours
    cl = cluster_and_neighbors(result.features)
    clusters_path = out_dir / "atlas_clusters.parquet"
    summary_path = out_dir / "atlas_cluster_summary.parquet"
    neighbors_path = out_dir / "atlas_neighbors.parquet"
    write_parquet(cl["clusters"], clusters_path)
    write_parquet(cl["summary"], summary_path)
    write_parquet(cl["neighbors"], neighbors_path)

    # 4. Trajectory (optional)
    traj_path = None
    if trajectory:
        traj = build_trajectory(fbref, understat, season_start=season_start, season_end=season_end)
        if not traj.empty:
            traj_path = out_dir / "atlas_trajectory.parquet"
            write_parquet(traj, traj_path)
        else:
            logger.info("No trajectory output (insufficient %s data).", season_end)

    return {
        "features": feat_path,
        "metrics": metrics_path,
        "coords": coords_path,
        "loadings": loadings_path,
        "clusters": clusters_path,
        "summary": summary_path,
        "neighbors": neighbors_path,
        "trajectory": traj_path,
    }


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
    parser.add_argument(
        "--no-trajectory", action="store_true",
        help="Skip trajectory step (faster; useful when 25/26 data is empty).",
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    paths = run_atlas(
        Path(args.fbref),
        Path(args.understat),
        trajectory=not args.no_trajectory,
    )
    logger.info("Atlas outputs:")
    for k, p in paths.items():
        logger.info("  %-12s %s", k, p if p else "(skipped)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
