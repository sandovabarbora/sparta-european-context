"""Offline tests for atlas_features — synthetic fixtures, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sparta_european_context.atlas_features import (
    ALL_METRICS,
    IMPUTED_METRICS,
    IMPUTER_FEATURES,
    apply_imputer,
    check_correlations,
    extract_fbref_features,
    join_understat,
    train_imputer,
    z_score_features,
)


# ---------------------------------------------------------------------------
# Fixture builders
# ---------------------------------------------------------------------------


def _fbref_long_fixture(n_clubs: int = 12) -> pd.DataFrame:
    """Synthetic FBref long-format frame mimicking soccerdata output shape."""
    rng = np.random.default_rng(seed=42)
    teams = [f"Team_{i}" for i in range(n_clubs)]
    league = "ENG-Premier League"
    season = "2024-2025"

    rows = []
    for team in teams:
        # standard — real FBref-after-flatten cols
        rows.append({
            "team": team, "__league": league, "__season": season,
            "__stat_type": "standard",
            "Playing Time_90s": 38.0,
            "Playing Time_MP": 38, "Poss": float(rng.uniform(40, 60)),
            "Performance_Gls": int(rng.integers(20, 80)),
            "Performance_Ast": int(rng.integers(15, 60)),
            "Performance_CrdY": int(rng.integers(40, 100)),
            "Performance_CrdR": int(rng.integers(0, 5)),
            "Per 90 Minutes_Gls": float(rng.uniform(0.8, 2.5)),
            "Per 90 Minutes_Ast": float(rng.uniform(0.5, 1.8)),
        })
        # shooting
        rows.append({
            "team": team, "__league": league, "__season": season,
            "__stat_type": "shooting",
            "Playing Time_90s": 38.0,
            "Standard_Sh/90": float(rng.uniform(8.0, 18.0)),
            "Standard_SoT%": float(rng.uniform(25.0, 40.0)),
        })
        # misc — uses real FBref-after-flatten column names
        rows.append({
            "team": team, "__league": league, "__season": season,
            "__stat_type": "misc",
            "Playing Time_90s": 38.0,
            "Performance_Fls": int(rng.integers(300, 600)),
            "Performance_Crs": int(rng.integers(200, 800)),
        })
    return pd.DataFrame(rows)


def _understat_fixture(teams: list[str], league: str = "ENG-Premier League") -> pd.DataFrame:
    """Synthetic Understat per-team-season aggregates."""
    rng = np.random.default_rng(seed=123)
    rows = []
    for team in teams:
        rows.append({
            "team": team,
            "__league": league,
            "__season": "2024-2025",
            "n_matches": 38,
            "xg_per90": float(rng.uniform(0.9, 2.3)),
            "xga_per90": float(rng.uniform(0.9, 2.0)),
            "deep_completions_per90": float(rng.uniform(4.0, 12.0)),
            "ppda_avg": float(rng.uniform(8.0, 15.0)),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_extract_fbref_features_round_trip_shape() -> None:
    long = _fbref_long_fixture(n_clubs=8)
    fb = extract_fbref_features(long)
    assert len(fb) == 8
    for col in ("possession_pct", "shots_per90", "sot_pct", "cards_per90",
                "fouls_per90", "crosses_per90"):
        assert col in fb.columns
    assert fb["possession_pct"].between(40, 60).all()
    # crosses_per90 is the season-total Performance_Crs divided by 38 (90s) —
    # for random ints 200..800 over 38 matches this ranges roughly 5..21.
    assert fb["crosses_per90"].between(5.0, 22.0).all()


def test_join_understat_marks_has_understat() -> None:
    fb_long = _fbref_long_fixture(n_clubs=6)
    fb = extract_fbref_features(fb_long)
    us = _understat_fixture(teams=fb["team"].head(4).tolist())
    joined = join_understat(fb, us)
    assert joined["has_understat"].sum() == 4
    # Unmatched rows have NaN xG
    assert joined.loc[~joined["has_understat"], "xg_per90"].isna().all()
    # press_intensity computed from PPDA on the matched rows
    assert joined.loc[joined["has_understat"], "press_intensity"].notna().all()


def test_train_imputer_returns_models_and_metrics() -> None:
    # Need ≥30 paired rows for training; build a larger fixture
    fb_long = _fbref_long_fixture(n_clubs=40)
    fb = extract_fbref_features(fb_long)
    us = _understat_fixture(teams=fb["team"].tolist())
    joined = join_understat(fb, us)
    paired = joined[joined["has_understat"]]

    models, metrics = train_imputer(paired, n_splits=3)
    assert set(models.keys()) == set(IMPUTED_METRICS)
    for target, m in metrics.items():
        assert "r2_cv_mean" in m
        assert "alpha_chosen" in m
        # synthetic data may have weak R² — just sanity-check the dict shape
        assert isinstance(m["coefficients"], dict)
        assert set(m["coefficients"].keys()) == set(IMPUTER_FEATURES)


def test_apply_imputer_fills_missing_and_flags() -> None:
    fb_long = _fbref_long_fixture(n_clubs=40)
    fb = extract_fbref_features(fb_long)
    # Only first 30 have Understat data; last 10 are non-Big-5 analogs
    us = _understat_fixture(teams=fb["team"].head(30).tolist())
    joined = join_understat(fb, us)
    models, _ = train_imputer(joined[joined["has_understat"]], n_splits=3)
    filled = apply_imputer(joined, models)

    # Every previously-NaN target now has a value
    for target in IMPUTED_METRICS:
        assert filled[target].notna().all()
    # imputed_<target> flags True only for the 10 non-Big-5 rows
    for target in IMPUTED_METRICS:
        flag = filled[f"imputed_{target}"]
        assert flag.sum() == 10
    # n_imputed column == number of imputed metrics per row (4 for non-Big-5, 0 for Big-5)
    assert (filled.loc[~filled["has_understat"], "n_imputed"] == len(IMPUTED_METRICS)).all()
    assert (filled.loc[filled["has_understat"], "n_imputed"] == 0).all()


def test_z_score_uses_reference_mask_only() -> None:
    """Z-scoring against a Big-5 reference subset should not include imputed rows."""
    df = pd.DataFrame({
        "possession_pct": [50.0, 55.0, 60.0, 100.0],  # 100 = imputed outlier
    })
    ref = pd.Series([True, True, True, False])
    out = z_score_features(df, metrics=("possession_pct",), reference_mask=ref)
    # Standardization mean comes from rows 0-2 only (mean=55, sd~5)
    # Row 3 has z far above what it would be if standardized including itself
    z_row3 = out.loc[3, "possession_pct_z"]
    assert z_row3 > 5  # would have been ~1 if normalized in-set


def test_check_correlations_returns_high_pairs() -> None:
    df = pd.DataFrame({
        "a": np.arange(20, dtype=float),
        "b": np.arange(20, dtype=float) * 2.0,  # perfectly correlated with a
        "c": np.arange(20, dtype=float)[::-1] + 0.01 * np.random.randn(20),
    })
    offenders = check_correlations(df, metrics=("a", "b", "c"), threshold=0.95)
    pairs = {tuple(sorted([a, b])) for a, b, _ in offenders}
    assert ("a", "b") in pairs
