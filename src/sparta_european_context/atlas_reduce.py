"""Phase 2 — dimensionality reduction (PCA primary, UMAP secondary).

Two methods, complementary:
    PCA   — exact, linear, interpretable. Loadings tell us which raw
            metrics define each axis. Used as the *primary* map in the
            report because the analyst can validate the geometry against
            the loading vector. Brief §4.4.
    UMAP  — non-linear, preserves local neighbourhood structure better
            than PCA but global geometry is harder to interpret. Used
            as a *secondary* view in the methodology section.

Inputs:
    atlas_team_features.parquet  (output of atlas_features.py)
    expects ``_z`` columns for the 8 metrics

Outputs:
    atlas_coords.parquet
        one row per (league, season, team) with pca_x, pca_y, umap_x,
        umap_y, plus the metadata columns from atlas_features.

    atlas_pca_loadings.parquet
        per-metric loading on PC1 and PC2, with cumulative explained
        variance ratio. Goes into the report's methodology section.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from sparta_european_context.atlas_features import ALL_METRICS
from sparta_european_context.config import (
    PROCESSED_DIR,
    RANDOM_SEED,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)


def _z_columns(df: pd.DataFrame, metrics: tuple[str, ...] = ALL_METRICS) -> list[str]:
    """Resolve the standardized-column names. Raise if any missing."""
    cols = [f"{m}_z" for m in metrics]
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise KeyError(
            f"Features frame missing z-score columns {missing}. "
            "Did you run atlas_features.py?"
        )
    return cols


def fit_pca(
    features: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    n_components: int = 2,
    seed: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit PCA on the z-scored 8D space.

    Returns:
        (coords, loadings) where:
            coords: per-row pca_x, pca_y (n_components dims)
            loadings: per-metric loading on each PC + explained_variance_ratio
    """
    from sklearn.decomposition import PCA

    z_cols = _z_columns(features, metrics)
    valid = features[z_cols].notna().all(axis=1)
    if valid.sum() < n_components + 1:
        raise ValueError(
            f"PCA needs ≥{n_components + 1} rows with all z-cols populated; "
            f"got {valid.sum()}"
        )

    X = features.loc[valid, z_cols].values
    pca = PCA(n_components=n_components, random_state=seed)
    XY = pca.fit_transform(X)

    coords = pd.DataFrame(
        XY,
        index=features.loc[valid].index,
        columns=[f"pc{i+1}" for i in range(n_components)],
    )
    # Rename PC1/PC2 → pca_x/pca_y for the report
    if n_components >= 2:
        coords = coords.rename(columns={"pc1": "pca_x", "pc2": "pca_y"})

    # Per-metric loadings (one row per metric)
    pc_cols = [f"pc{i+1}" for i in range(n_components)]
    loadings = pd.DataFrame(pca.components_.T, index=metrics, columns=pc_cols)
    # Append two summary rows with the same column layout, so the table is
    # readable as-is: metric loadings on top, variance breakdown at bottom.
    loadings.loc["__variance__"] = list(pca.explained_variance_ratio_)
    loadings.loc["__cumulative__"] = list(pca.explained_variance_ratio_.cumsum())

    logger.info(
        "PCA: %d rows × %d metrics → %d components, explained variance %s",
        len(X), len(metrics), n_components,
        [f"{x:.3f}" for x in pca.explained_variance_ratio_],
    )
    return coords, loadings


def fit_umap(
    features: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    n_neighbors: int = 8,
    min_dist: float = 0.3,
    metric: str = "euclidean",
    seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Fit UMAP on the z-scored 8D space.

    Defaults per brief §4.4: n_neighbors=8, min_dist=0.3, metric=euclidean,
    random_state=42. Tuning UMAP often changes the picture more than the
    underlying signal does — these defaults are conservative.
    """
    import umap

    z_cols = _z_columns(features, metrics)
    valid = features[z_cols].notna().all(axis=1)
    X = features.loc[valid, z_cols].values

    reducer = umap.UMAP(
        n_neighbors=min(n_neighbors, max(2, len(X) - 1)),
        min_dist=min_dist,
        metric=metric,
        random_state=seed,
        n_components=2,
    )
    XY = reducer.fit_transform(X)
    coords = pd.DataFrame(
        XY,
        index=features.loc[valid].index,
        columns=["umap_x", "umap_y"],
    )
    logger.info(
        "UMAP: %d rows × %d metrics → 2 components (n_neighbors=%d, min_dist=%.2f)",
        len(X), len(metrics), reducer.n_neighbors, min_dist,
    )
    return coords


def reduce_all(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run PCA + UMAP and join coordinates back onto the features frame.

    Returns:
        (coords_frame, pca_loadings)
            coords_frame columns: passthrough metadata + pca_x, pca_y,
                                  umap_x, umap_y
            pca_loadings: per-metric PC loading + variance breakdown
    """
    pca_coords, loadings = fit_pca(features)
    try:
        umap_coords = fit_umap(features)
    except Exception as exc:  # noqa: BLE001
        # UMAP can fail with small n; degrade gracefully and let PCA carry the report.
        logger.warning("UMAP failed (%s) — falling back to PCA-only", exc)
        umap_coords = pd.DataFrame(
            np.nan, index=pca_coords.index, columns=["umap_x", "umap_y"]
        )

    meta_cols = [
        c for c in (
            "team", "display_name", "league", "season", "cohort", "country",
            "source_flag", "n_imputed", "has_understat",
        ) if c in features.columns
    ]
    out = features.loc[pca_coords.index, meta_cols].copy()
    out = out.join(pca_coords).join(umap_coords)
    return out.reset_index(drop=True), loadings


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=str,
        default=str(PROCESSED_DIR / "atlas_team_features.parquet"),
    )
    parser.add_argument(
        "--out-coords", type=str,
        default=str(PROCESSED_DIR / "atlas_coords.parquet"),
    )
    parser.add_argument(
        "--out-loadings", type=str,
        default=str(PROCESSED_DIR / "atlas_pca_loadings.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    features = pd.read_parquet(args.features)
    coords, loadings = reduce_all(features)
    write_parquet(coords, Path(args.out_coords))
    write_parquet(loadings.reset_index().rename(columns={"index": "metric"}),
                  Path(args.out_loadings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
