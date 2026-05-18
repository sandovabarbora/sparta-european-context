"""Offline tests for Phase 4 render — synthetic fixtures, no network."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from sparta_european_context.render import (
    SPARTA_KEY,
    _loadings_to_template,
    _scout_profile_groups,
    build_context,
    render_atlas_svg,
    render_html,
)


# ---------------------------------------------------------------------------
# Fixtures (matching Phase 2/3 output schemas)
# ---------------------------------------------------------------------------


def _coords_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"team": "Sparta Praha", "display_name": SPARTA_KEY,
         "league": "CZE-Czech First League", "season": "2024-2025",
         "pca_x": -0.5, "pca_y": 0.8, "cluster_id": 2, "cohort": "cl_league_phase"},
        {"team": "Arsenal", "display_name": "Arsenal",
         "league": "ENG-Premier League", "season": "2024-2025",
         "pca_x": 2.1, "pca_y": -0.3, "cluster_id": 0, "cohort": "cl_league_phase"},
        {"team": "Slavia Praha", "display_name": "Slavia Praha",
         "league": "CZE-Czech First League", "season": "2024-2025",
         "pca_x": -0.3, "pca_y": 0.9, "cluster_id": 2, "cohort": "czech_reference"},
    ])


def _loadings_fixture() -> pd.DataFrame:
    return pd.DataFrame(
        {"pc1": [0.45, 0.31, -0.22, 0.18],
         "pc2": [-0.12, 0.55, 0.41, 0.30]},
        index=["xg_per90", "xga_per90", "possession_pct", "shots_per90"],
    ).pipe(lambda d: pd.concat([
        d,
        pd.DataFrame({"pc1": [0.42, 0.71], "pc2": [0.28, 0.71]},
                     index=["__variance__", "__cumulative__"]),
    ]))


def _summary_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"cluster_id": 0, "n_members": 5, "auto_label": "high_xg · low_press",
         "members": "Arsenal; Liverpool; Man City"},
        {"cluster_id": 2, "n_members": 3, "auto_label": "low_xg · high_cards",
         "members": "Sparta Praha; Slavia Praha; PAOK"},
    ])


def _neighbors_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"focus_team": SPARTA_KEY, "focus_league": "CZE-Czech First League",
         "focus_season": "2024-2025", "distance_type": "euclidean", "rank": 1,
         "neighbor_team": "Slavia Praha", "neighbor_league": "CZE-Czech First League",
         "distance": 0.42},
        {"focus_team": SPARTA_KEY, "focus_league": "CZE-Czech First League",
         "focus_season": "2024-2025", "distance_type": "euclidean", "rank": 2,
         "neighbor_team": "PAOK", "neighbor_league": "GRE-Super League",
         "distance": 0.51},
        {"focus_team": SPARTA_KEY, "focus_league": "CZE-Czech First League",
         "focus_season": "2024-2025", "distance_type": "cosine", "rank": 1,
         "neighbor_team": "Ferencváros", "neighbor_league": "HUN-NB I",
         "distance": 0.08},
    ])


def _scout_matches_fixture() -> pd.DataFrame:
    return pd.DataFrame([
        {"profile_key": "press_resistant_cm", "profile_name": "Press-resistant CM",
         "rank": 1, "player": "Joey Veerman", "position": "CM",
         "team": "PSV Eindhoven", "league": "NED-Eredivisie",
         "age": 27, "market_value_eur": 27_000_000, "similarity": 0.91},
        {"profile_key": "press_resistant_cm", "profile_name": "Press-resistant CM",
         "rank": 2, "player": "Lukas Provod", "position": "LW",
         "team": "Slavia Praha", "league": "CZE-Czech First League",
         "age": 29, "market_value_eur": 8_000_000, "similarity": 0.86},
    ])


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_render_atlas_svg_returns_svg_string() -> None:
    svg = render_atlas_svg(_coords_fixture(), _loadings_fixture())
    assert svg.startswith("<svg") or "<svg" in svg[:200]
    # Sparta name appears as an annotation
    assert SPARTA_KEY in svg
    # Cluster legend labels appear
    assert "Klastr" in svg


def test_loadings_to_template_handles_summary_rows() -> None:
    ld = _loadings_fixture()
    out = _loadings_to_template(ld)
    metric_names = [m["metric"] for m in out["metrics"]]
    assert "__variance__" not in metric_names
    assert "__cumulative__" not in metric_names
    assert out["variance"]["pc1"] == pytest.approx(0.42)
    assert out["cumulative"]["pc2"] == pytest.approx(0.71)


def test_scout_profile_groups_buckets_by_profile() -> None:
    matches = _scout_matches_fixture()
    groups = _scout_profile_groups(matches)
    assert len(groups) == 1
    assert groups[0]["profile_key"] == "press_resistant_cm"
    assert len(groups[0]["candidates"]) == 2


def test_render_html_end_to_end_produces_complete_document(tmp_path: Path) -> None:
    """Build a full context from synthetic fixtures and render the template."""
    # Stage fixtures as parquet so build_context() reads them naturally.
    fixtures_dir = tmp_path / "processed"
    fixtures_dir.mkdir()
    _coords_fixture().to_parquet(fixtures_dir / "atlas_coords.parquet", index=False)
    _loadings_fixture().reset_index().rename(columns={"index": "metric"}).to_parquet(
        fixtures_dir / "atlas_pca_loadings.parquet", index=False,
    )
    _summary_fixture().to_parquet(fixtures_dir / "atlas_cluster_summary.parquet", index=False)
    _neighbors_fixture().to_parquet(fixtures_dir / "atlas_neighbors.parquet", index=False)
    _scout_matches_fixture().to_parquet(fixtures_dir / "scout_matches.parquet", index=False)
    # Cluster assignments — synthesize minimal frame for Sparta-cluster lookup
    pd.DataFrame([
        {"team": "Sparta Praha", "display_name": SPARTA_KEY,
         "league": "CZE-Czech First League", "season": "2024-2025",
         "cluster_id": 2},
    ]).to_parquet(fixtures_dir / "atlas_clusters.parquet", index=False)
    # Features frame for has_understat counts
    pd.DataFrame([
        {"team": "Sparta Praha", "league": "CZE-Czech First League",
         "season": "2024-2025", "has_understat": False},
        {"team": "Arsenal", "league": "ENG-Premier League",
         "season": "2024-2025", "has_understat": True},
    ]).to_parquet(fixtures_dir / "atlas_team_features.parquet", index=False)
    # Imputer metrics
    import json
    (fixtures_dir / "atlas_imputer_metrics.json").write_text(
        json.dumps({"xg_per90": {"r2_cv_mean": 0.87, "r2_cv_std": 0.05,
                                  "alpha_chosen": 1.0, "n_train": 78,
                                  "coefficients": {}}}),
        encoding="utf-8",
    )

    from sparta_european_context.config import TEMPLATES_DIR
    ctx = build_context(fixtures_dir)
    html = render_html(ctx, templates_dir=TEMPLATES_DIR)

    # Sanity checks
    assert "<html" in html and "</html>" in html
    assert "Sparta Praha" in html
    assert "Slavia Praha" in html
    assert "Joey Veerman" in html  # scout candidate
    assert "Omezení této analýzy" in html  # Czech limitations
    # Atlas SVG embedded inline
    assert "<svg" in html
    # Imputer R² value rendered
    assert "0,87" in html or "0.87" in html
