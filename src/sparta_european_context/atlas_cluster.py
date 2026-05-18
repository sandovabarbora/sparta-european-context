"""Phase 2 — KMeans clustering + nearest-neighbour lookup in 8D z-score space.

Per brief §4.5:
    - KMeans n_clusters=5 on the standardized 8D vectors (NOT the 2D PCA
      projection — clustering on PCA loses the dimensions not captured
      in the top 2 PCs).
    - For each cluster: descriptive label auto-suggested from the top-2
      metric z-score means within the cluster; brief expects hand editing
      afterward in the report layer.
    - For each club: 5 nearest by Euclidean + 5 by cosine in 8D. Brief
      §4.5 notes these often disagree at this scale — both are reported
      so the analyst can see when they do.

Outputs:
    data/processed/atlas_clusters.parquet
        per (league, season, team): cluster_id, cluster_label (auto)
    data/processed/atlas_cluster_summary.parquet
        per cluster: n_members, mean z-score per metric, auto label,
        member list (semicolon-joined display_names)
    data/processed/atlas_neighbors.parquet
        per club × per metric_type (euclidean | cosine): rank, neighbor
        team, distance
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

N_CLUSTERS_DEFAULT: int = 5
N_NEIGHBORS_DEFAULT: int = 5


# ---------------------------------------------------------------------------
# Clustering
# ---------------------------------------------------------------------------


def _z_cols(features: pd.DataFrame, metrics: tuple[str, ...]) -> list[str]:
    cols = [f"{m}_z" for m in metrics]
    missing = [c for c in cols if c not in features.columns]
    if missing:
        raise KeyError(f"features missing z-score cols: {missing}")
    return cols


def fit_kmeans(
    features: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    n_clusters: int = N_CLUSTERS_DEFAULT,
    seed: int = RANDOM_SEED,
    corpus_only: bool = True,
) -> tuple[pd.DataFrame, "KMeans"]:
    """Run KMeans on the z-scored 8D space. Returns (cluster_assignments, model).

    Args:
        corpus_only: If True (default), restrict clustering to rows with a
            display_name (the ~45 corpus clubs). Otherwise, all scraped
            clubs from every fetched league get clustered — that produces
            a giant cluster of "small leagues" that swallows Sparta into a
            55-member mega-bucket and dilutes the per-cohort signal.
    """
    from sklearn.cluster import KMeans

    cols = _z_cols(features, metrics)
    valid = features[cols].notna().all(axis=1)
    if corpus_only and "display_name" in features.columns:
        valid = valid & features["display_name"].notna()
    if valid.sum() < n_clusters:
        raise ValueError(
            f"Need at least {n_clusters} valid rows for KMeans; got {valid.sum()}"
        )

    X = features.loc[valid, cols].values
    km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=10)
    labels = km.fit_predict(X)

    out = features.loc[valid, ["team", "league", "season"]].copy()
    if "display_name" in features.columns:
        out["display_name"] = features.loc[valid, "display_name"].values
    out["cluster_id"] = labels

    logger.info(
        "KMeans: %d rows → %d clusters, inertia=%.2f (corpus_only=%s)",
        len(X), n_clusters, km.inertia_, corpus_only,
    )
    return out, km


# ---------------------------------------------------------------------------
# Cluster summary + auto-labels
# ---------------------------------------------------------------------------


def summarize_clusters(
    features: pd.DataFrame,
    cluster_df: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    label_top_n: int = 2,
) -> pd.DataFrame:
    """For each cluster: mean z-score per metric + auto-label from top metrics.

    Auto-label format: ``high_<metric1>_high_<metric2>`` for the two metrics
    whose cluster-mean z-score has the largest absolute value. Sign-prefixed
    so the label reads in plain football English ("low_xg high_press" =
    defensive press-heavy cluster).
    """
    cols = _z_cols(features, metrics)
    work = features.merge(
        cluster_df[["team", "league", "season", "cluster_id"]],
        on=["team", "league", "season"],
        how="inner",
    )

    rows = []
    for cid, g in work.groupby("cluster_id"):
        means = g[cols].mean()
        # Strip the _z suffix for label readability
        ranked = means.abs().sort_values(ascending=False)
        top = ranked.head(label_top_n).index.tolist()
        label_parts = []
        for col_z in top:
            m = col_z.removesuffix("_z")
            sign = "high" if means[col_z] > 0 else "low"
            label_parts.append(f"{sign}_{m}")
        auto_label = " · ".join(label_parts)

        members = sorted(g.get("display_name", g["team"]).dropna().astype(str).unique())
        row = {
            "cluster_id": int(cid),
            "n_members": len(g),
            "auto_label": auto_label,
            "members": "; ".join(members),
        }
        for col_z in cols:
            row[col_z + "_mean"] = float(means[col_z])
        rows.append(row)

    return pd.DataFrame(rows).sort_values("cluster_id").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Nearest neighbours
# ---------------------------------------------------------------------------


def find_neighbors(
    features: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    k: int = N_NEIGHBORS_DEFAULT,
    corpus_only: bool = True,
) -> pd.DataFrame:
    """For every CORPUS club, return top-k nearest by Euclidean AND by cosine.

    Distances are computed in the full 8D space across all rows (so the
    neighbour graph is informed by every scraped club). The output is then
    filtered:
        * focus rows: only clubs with a display_name (i.e. our corpus)
        * neighbour rows: same — we don't recommend "Hradec Králové" as a
          peer when it's not in the corpus

    Set corpus_only=False to disable both filters (useful for sanity
    notebooks).
    """
    from sklearn.metrics.pairwise import cosine_distances, euclidean_distances

    cols = _z_cols(features, metrics)
    valid = features[cols].notna().all(axis=1)
    work = features.loc[valid].reset_index(drop=True)
    X = work[cols].values
    in_corpus = work["display_name"].notna() if "display_name" in work.columns else pd.Series(
        [True] * len(work)
    )

    if len(work) < k + 1:
        raise ValueError(f"Need ≥{k + 1} valid rows for k={k} neighbours; got {len(work)}")

    euc = euclidean_distances(X)
    cos = cosine_distances(X)
    np.fill_diagonal(euc, np.inf)
    np.fill_diagonal(cos, np.inf)

    rows = []
    for i, focus in work.iterrows():
        if corpus_only and not in_corpus.iloc[i]:
            continue
        focus_display = focus.get("display_name") or focus["team"]
        for dist_type, mat in (("euclidean", euc), ("cosine", cos)):
            # Get sorted neighbour indices, then filter to corpus before slicing top-k
            sorted_idx = np.argsort(mat[i])
            if corpus_only:
                sorted_idx = [j for j in sorted_idx if in_corpus.iloc[j]]
            nn_idx = sorted_idx[:k]
            for rank, j in enumerate(nn_idx, start=1):
                neighbor = work.iloc[j]
                neighbor_display = neighbor.get("display_name") or neighbor["team"]
                rows.append({
                    "focus_team": focus_display,
                    "focus_league": focus["league"],
                    "focus_season": focus["season"],
                    "distance_type": dist_type,
                    "rank": rank,
                    "neighbor_team": neighbor_display,
                    "neighbor_league": neighbor["league"],
                    "distance": float(mat[i, j]),
                })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def cluster_and_neighbors(
    features: pd.DataFrame,
    n_clusters: int = N_CLUSTERS_DEFAULT,
    k_neighbors: int = N_NEIGHBORS_DEFAULT,
) -> dict[str, pd.DataFrame]:
    """Run the full Phase 2c pipeline: cluster + summary + neighbors."""
    cluster_df, _ = fit_kmeans(features, n_clusters=n_clusters)
    summary = summarize_clusters(features, cluster_df)
    neighbors = find_neighbors(features, k=k_neighbors)
    return {
        "clusters": cluster_df,
        "summary": summary,
        "neighbors": neighbors,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--features", type=str,
        default=str(PROCESSED_DIR / "atlas_team_features.parquet"),
    )
    parser.add_argument("--n-clusters", type=int, default=N_CLUSTERS_DEFAULT)
    parser.add_argument("--k-neighbors", type=int, default=N_NEIGHBORS_DEFAULT)
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    features = pd.read_parquet(args.features)
    result = cluster_and_neighbors(features, n_clusters=args.n_clusters,
                                   k_neighbors=args.k_neighbors)
    write_parquet(result["clusters"], PROCESSED_DIR / "atlas_clusters.parquet")
    write_parquet(result["summary"], PROCESSED_DIR / "atlas_cluster_summary.parquet")
    write_parquet(result["neighbors"], PROCESSED_DIR / "atlas_neighbors.parquet")
    return 0


if __name__ == "__main__":
    sys.exit(main())
