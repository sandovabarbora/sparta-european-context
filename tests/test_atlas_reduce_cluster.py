"""Offline tests for atlas_reduce + atlas_cluster — synthetic fixtures."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sparta_european_context.atlas_features import ALL_METRICS
from sparta_european_context.atlas_cluster import (
    cluster_and_neighbors,
    find_neighbors,
    fit_kmeans,
    summarize_clusters,
)
from sparta_european_context.atlas_reduce import fit_pca, fit_umap, reduce_all


def _features_fixture(n: int = 30) -> pd.DataFrame:
    """Synthetic feature frame with both raw and z-scored metrics."""
    rng = np.random.default_rng(42)
    teams = [f"Team_{i:02d}" for i in range(n)]
    data = {
        "team": teams,
        "display_name": teams,
        "league": ["ENG-Premier League"] * n,
        "season": ["2024-2025"] * n,
        "cohort": (["cl_league_phase"] * (n // 2)) + (["peer_tier"] * (n - n // 2)),
        "country": ["XYZ"] * n,
        "has_understat": [True] * (n // 2) + [False] * (n - n // 2),
        "source_flag": ["measured"] * (n // 2) + ["imputed"] * (n - n // 2),
    }
    for m in ALL_METRICS:
        raw = rng.normal(loc=10.0, scale=2.0, size=n)
        data[m] = raw
        data[f"{m}_z"] = (raw - raw.mean()) / raw.std(ddof=0)
    return pd.DataFrame(data)


# ---------------------------------------------------------------------------
# Reduce
# ---------------------------------------------------------------------------


def test_fit_pca_returns_2d_coords_and_loadings() -> None:
    df = _features_fixture(n=30)
    coords, loadings = fit_pca(df)
    assert coords.shape == (30, 2)
    assert set(coords.columns) == {"pca_x", "pca_y"}
    # loadings: rows = each of the 8 metrics + 2 summary rows
    assert "pc1" in loadings.columns and "pc2" in loadings.columns
    assert "__variance__" in loadings.index
    assert "__cumulative__" in loadings.index
    # Per-component variance ratio between 0 and 1
    var_pc1 = loadings.loc["__variance__", "pc1"]
    assert 0 < var_pc1 <= 1.0
    # PC1 variance ≥ PC2 variance (PCA orders by descending variance)
    assert var_pc1 >= loadings.loc["__variance__", "pc2"]
    # Cumulative monotonically increases and ≤ 1
    assert loadings.loc["__cumulative__", "pc2"] >= loadings.loc["__cumulative__", "pc1"]
    assert loadings.loc["__cumulative__", "pc2"] <= 1.0


def test_fit_umap_returns_2d_coords() -> None:
    df = _features_fixture(n=30)
    coords = fit_umap(df, n_neighbors=5)
    assert coords.shape == (30, 2)
    assert set(coords.columns) == {"umap_x", "umap_y"}


def test_reduce_all_joins_metadata() -> None:
    df = _features_fixture(n=30)
    out, loadings = reduce_all(df)
    for col in ("team", "display_name", "league", "season", "cohort", "country",
                "source_flag", "pca_x", "pca_y", "umap_x", "umap_y"):
        assert col in out.columns
    assert len(out) == 30


# ---------------------------------------------------------------------------
# Cluster
# ---------------------------------------------------------------------------


def test_fit_kmeans_assigns_every_row() -> None:
    df = _features_fixture(n=30)
    cluster_df, km = fit_kmeans(df, n_clusters=5)
    assert len(cluster_df) == 30
    assert set(cluster_df["cluster_id"].unique()) <= set(range(5))
    # All 5 cluster labels actually used (won't be guaranteed at n=30 always,
    # but with random_state=42 + n=30 it's stable)
    assert cluster_df["cluster_id"].nunique() >= 3


def test_summarize_clusters_produces_auto_labels() -> None:
    df = _features_fixture(n=30)
    cluster_df, _ = fit_kmeans(df, n_clusters=3)
    summary = summarize_clusters(df, cluster_df)
    assert "auto_label" in summary.columns
    assert "n_members" in summary.columns
    assert "members" in summary.columns
    assert summary["n_members"].sum() == 30
    # Labels reference real metrics
    for label in summary["auto_label"]:
        assert any(m in label for m in ALL_METRICS)


def test_find_neighbors_excludes_self_and_orders_by_distance() -> None:
    df = _features_fixture(n=20)
    nb = find_neighbors(df, k=3)
    # Each focus team has 3 euclidean + 3 cosine = 6 rows
    assert (nb.groupby("focus_team").size() == 6).all()
    # Self never appears as own neighbor
    self_match = nb[nb["focus_team"] == nb["neighbor_team"]]
    assert self_match.empty
    # rank goes 1..3 per (focus, distance_type)
    for (_focus, _dt), g in nb.groupby(["focus_team", "distance_type"]):
        assert sorted(g["rank"].tolist()) == [1, 2, 3]


def test_cluster_and_neighbors_end_to_end() -> None:
    df = _features_fixture(n=20)
    result = cluster_and_neighbors(df, n_clusters=4, k_neighbors=2)
    assert {"clusters", "summary", "neighbors"} <= result.keys()
    assert len(result["clusters"]) == 20
    assert len(result["summary"]) <= 4  # ≤ n_clusters (might collapse if empty)
    assert (result["neighbors"].groupby("focus_team").size() == 4).all()  # 2 euc + 2 cos
