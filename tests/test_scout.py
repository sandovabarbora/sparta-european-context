"""Offline tests for Phase 3 Scout — synthetic fixtures, no network."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sparta_european_context.scout_corpus import (
    PLAYER_FEATURES,
    apply_filters,
    per_position_zscore,
    _primary_position_group,
)
from sparta_european_context.scout_similarity import (
    ScoutProfile,
    _cosine_similarity_matrix,
    _profile_vector,
    score_all_profiles,
    score_profile,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


def _candidate_fixture(n: int = 60) -> pd.DataFrame:
    """Synthetic player corpus already enriched + z-scored.

    Mix of positions and ages so filters + per-position math both exercised.
    """
    rng = np.random.default_rng(42)
    pos_choices = ["MF", "DF", "FW", "GK"]
    rows = []
    for i in range(n):
        pos = pos_choices[i % 4]
        rows.append({
            "player": f"Player_{i:03d}",
            "team": f"Club_{i % 12}",
            "league": "NED-Eredivisie" if i % 2 == 0 else "BEL-Belgian Pro League",
            "season": "2024-2025",
            "position": pos,
            "position_group": pos,
            "age": int(rng.integers(17, 30)),
            "market_value_eur": int(rng.integers(500_000, 15_000_000)),
            "minutes": int(rng.integers(800, 3200)),
            "minutes_per90": float(rng.uniform(10, 35)),
            "goals_per90": float(rng.uniform(0.0, 0.9)),
            "assists_per90": float(rng.uniform(0.0, 0.5)),
            "shots_per90": float(rng.uniform(0.5, 4.0)),
            "sot_pct": float(rng.uniform(20.0, 50.0)),
            "cards_per90": float(rng.uniform(0.1, 0.6)),
            "fouls_per90": float(rng.uniform(0.5, 2.5)),
            "aerials_won_pct": float(rng.uniform(35.0, 75.0)),
            "tfmkt_id": 1000 + i,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Position grouping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("pos,expected", [
    ("MF", "MF"),
    ("MF,FW", "MF"),
    ("CB", "DF"),
    ("LW,RW", "FW"),
    ("GK", "GK"),
    ("", ""),
    ("LB", "DF"),
])
def test_primary_position_group_handles_compound(pos: str, expected: str) -> None:
    assert _primary_position_group(pos) == expected


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def test_apply_filters_respects_thresholds() -> None:
    df = _candidate_fixture(n=60)
    filters = {
        "min_age": 18,
        "max_age": 23,
        "max_market_value_eur": 5_000_000,
        "min_minutes_2024_25": 1500,
        "positions": ["MF", "DF", "FW"],
    }
    filtered = apply_filters(df, filters=filters)
    assert filtered["age"].between(18, 23).all()
    assert (filtered["market_value_eur"] <= 5_000_000).all()
    assert (filtered["minutes"] >= 1500).all()
    assert set(filtered["position_group"]) <= {"MF", "DF", "FW"}
    # No GKs should remain
    assert (filtered["position_group"] != "GK").all()


def test_apply_filters_drops_age_nan() -> None:
    df = _candidate_fixture(n=20)
    df.loc[0, "age"] = None
    filtered = apply_filters(df, filters={"min_age": 18, "max_age": 23})
    assert (filtered["player"] != df.loc[0, "player"]).all()


# ---------------------------------------------------------------------------
# Per-position z-scoring
# ---------------------------------------------------------------------------


def test_per_position_zscore_within_group() -> None:
    df = _candidate_fixture(n=60)
    out = per_position_zscore(df, features=("goals_per90", "shots_per90"))
    # New columns exist
    assert "goals_per90_z" in out.columns
    assert "shots_per90_z" in out.columns
    # Within each position group, z-scores have mean ~0, std ~1 (or 0)
    for grp in out["position_group"].unique():
        sub = out[out["position_group"] == grp]
        if len(sub) >= 3:
            z = pd.to_numeric(sub["goals_per90_z"], errors="coerce")
            assert abs(z.mean()) < 1e-6
            assert abs(z.std(ddof=0) - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# Similarity math
# ---------------------------------------------------------------------------


def test_cosine_similarity_perfect_match_equals_one() -> None:
    target = np.array([1.0, 0.5, -0.3])
    X = np.vstack([target, target * 2.0, -target])  # 3 rows
    sims = _cosine_similarity_matrix(X, target)
    assert sims[0] == pytest.approx(1.0)
    assert sims[1] == pytest.approx(1.0)   # same direction, larger magnitude
    assert sims[2] == pytest.approx(-1.0)  # opposite direction


def test_profile_vector_aligns_keys_to_features() -> None:
    profile = ScoutProfile(
        key="test", display_name="Test", position_filter=("MF",),
        rationale="",
        target_vector={"goals_per90": 1.5, "shots_per90": -0.5},
    )
    feature_names = ["goals_per90_z", "shots_per90_z", "assists_per90_z"]
    vec = _profile_vector(profile, feature_names)
    assert vec[0] == 1.5
    assert vec[1] == -0.5
    assert vec[2] == 0.0  # missing → neutral


def test_score_profile_returns_top_k() -> None:
    df = _candidate_fixture(n=40)
    z = per_position_zscore(df)
    profile = ScoutProfile(
        key="goalscorer",
        display_name="High-volume scorer",
        position_filter=("FW",),
        rationale="",
        target_vector={"goals_per90": 1.5, "shots_per90": 1.5, "sot_pct": 1.0},
    )
    # min_similarity=-1.0 disables the anti-similar filter — random synthetic
    # data won't reliably clear sim>0 so the raw top-K contract is what we
    # actually want to test here.
    matches = score_profile(z, profile, top_k=5, min_similarity=-1.0)
    assert len(matches) == 5
    # Only FW candidates
    assert (matches["position_group"] == "FW").all()
    # Similarity sorted descending
    sims = matches["similarity"].tolist()
    assert sims == sorted(sims, reverse=True)
    # Rank goes 1..5
    assert matches["rank"].tolist() == [1, 2, 3, 4, 5]


def test_score_all_profiles_concatenates() -> None:
    df = _candidate_fixture(n=40)
    z = per_position_zscore(df)
    profiles = [
        ScoutProfile("a", "A", ("FW",), "", {"goals_per90": 1.0}),
        ScoutProfile("b", "B", ("MF",), "", {"assists_per90": 1.0}),
    ]
    all_matches = score_all_profiles(
        z, profiles, top_k=3, min_similarity=-1.0, dedupe_players=False,
    )
    assert len(all_matches) == 6  # 2 profiles × 3 candidates
    assert set(all_matches["profile_key"].unique()) == {"a", "b"}
