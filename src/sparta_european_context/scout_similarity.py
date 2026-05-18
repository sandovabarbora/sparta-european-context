"""Phase 3 — similarity scoring of Scout candidates against profile targets.

Workflow:
    1. Read scout_candidates.parquet (per-position z-scored)
    2. Read config/scout_profiles.yaml (hand-curated target vectors)
    3. For each profile:
         - Filter candidates to allowed position_group
         - Compute cosine similarity between each candidate vector and the
           profile's target vector
         - Rank, return top-K
    4. Persist scout_matches.parquet (long-format: profile, rank, player, ...)

Why cosine, not Euclidean (per brief §5.4):
    A U23 playing time-limited minutes won't match a senior's absolute
    z-scores. Cosine measures *shape*: "this candidate's strengths line
    up with the profile's strengths, scaled or not". Euclidean would
    penalize the candidate just for being earlier in their career.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sparta_european_context.config import (
    CONFIG_DIR,
    PROCESSED_DIR,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ScoutProfile:
    """A hand-curated profile target. Loaded from scout_profiles.yaml."""

    key: str
    display_name: str
    position_filter: tuple[str, ...]
    rationale: str
    target_vector: dict[str, float]  # feature_name → target z-score
    addresses_gap: str = ""           # Sparta-specific gap this profile targets


def load_profiles(path: Path | None = None) -> list[ScoutProfile]:
    """Parse config/scout_profiles.yaml into typed records.

    Returns empty list if profiles section is empty (Day-7 work pending).
    """
    path = path or (CONFIG_DIR / "scout_profiles.yaml")
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    profiles_raw = raw.get("profiles") or []

    profiles = []
    for p in profiles_raw:
        profiles.append(ScoutProfile(
            key=p["key"],
            display_name=p["display_name"],
            position_filter=tuple(p.get("position_filter", [])),
            rationale=p.get("rationale", "").strip(),
            target_vector=dict(p.get("target_vector", {})),
            addresses_gap=p.get("addresses_gap", "").strip(),
        ))
    logger.info("Loaded %d scout profiles from %s", len(profiles), path)
    return profiles


# ---------------------------------------------------------------------------
# Similarity
# ---------------------------------------------------------------------------


def _profile_vector(
    profile: ScoutProfile,
    feature_names: list[str],
) -> np.ndarray:
    """Build a dense target vector aligned to feature_names.

    Missing features default to 0 (neutral preference). The yaml is keyed
    by raw metric name (e.g. ``progressive_passes_per90``); we look up
    the matching ``<metric>_z`` column.
    """
    vec = np.zeros(len(feature_names), dtype=float)
    for i, feat in enumerate(feature_names):
        # feat is e.g. "shots_per90_z" — strip suffix to match yaml key
        raw = feat.removesuffix("_z")
        if raw in profile.target_vector:
            vec[i] = float(profile.target_vector[raw])
    return vec


def _cosine_similarity_matrix(X: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Cosine sim between each row of X and the target vector. Returns shape (N,)."""
    x_norm = np.linalg.norm(X, axis=1)
    t_norm = np.linalg.norm(target)
    denom = x_norm * t_norm
    denom = np.where(denom == 0, np.nan, denom)
    return (X @ target) / denom


def score_profile(
    candidates: pd.DataFrame,
    profile: ScoutProfile,
    feature_names: list[str] | None = None,
    top_k: int = 5,
    min_similarity: float = 0.0,
) -> pd.DataFrame:
    """Rank candidates by cosine similarity to a single profile's target vector.

    Position filter applied first; then cosine similarity on the listed
    ``<feature>_z`` columns. Returns up to top-K rows where similarity
    exceeds ``min_similarity`` (default 0.3, drops anti-similar candidates
    that previously padded the published tables).
    """
    # Resolve feature columns (default: every *_z column in the frame)
    if feature_names is None:
        feature_names = [c for c in candidates.columns if c.endswith("_z")]
    if not feature_names:
        raise ValueError("No z-score columns found in candidates frame.")

    pool = candidates
    if profile.position_filter:
        pool = pool[pool["position_group"].isin(profile.position_filter)]
    if pool.empty:
        logger.warning("Profile %s: no candidates after position filter", profile.key)
        return pd.DataFrame()

    # Build matrix; drop rows missing any z-feature
    X = pool[feature_names].apply(pd.to_numeric, errors="coerce")
    valid = X.notna().all(axis=1)
    X = X.loc[valid].values
    pool_valid = pool.loc[valid].reset_index(drop=True)

    target = _profile_vector(profile, feature_names)
    if np.linalg.norm(target) == 0:
        logger.warning(
            "Profile %s: target vector is all-zero (placeholder?). Skipping.",
            profile.key,
        )
        return pd.DataFrame()

    sims = _cosine_similarity_matrix(X, target)
    pool_valid["similarity"] = sims
    pool_valid["profile_key"] = profile.key
    pool_valid["profile_name"] = profile.display_name
    pool_valid["profile_rationale"] = profile.rationale
    pool_valid["profile_addresses_gap"] = profile.addresses_gap

    # Drop anti-similar candidates before ranking. A table titled
    # "candidates ranked by similarity to ideal profile" cannot publish
    # rows with similarity = -0.7 without reading as broken.
    pool_valid = pool_valid[pool_valid["similarity"] > min_similarity]
    if pool_valid.empty:
        logger.info(
            "Profile %s: no candidate cleared min_similarity=%.2f",
            profile.key, min_similarity,
        )
        return pd.DataFrame()

    ranked = pool_valid.sort_values("similarity", ascending=False).head(top_k).copy()
    ranked["rank"] = range(1, len(ranked) + 1)
    return ranked


def score_all_profiles(
    candidates: pd.DataFrame,
    profiles: Iterable[ScoutProfile],
    feature_names: list[str] | None = None,
    top_k: int = 5,
    min_similarity: float = 0.0,
    dedupe_players: bool = True,
) -> pd.DataFrame:
    """Run score_profile for every profile and concat into one long frame.

    With ``dedupe_players=True`` (default), each player appears in only
    their single best-fit profile. Without dedup the same 7 MFs cycled
    through 4 tables; the dedup turns four parallel lists into a true
    partition.

    The dedup runs AFTER per-profile ranking, then we re-densify ranks
    so each surviving profile still numbers rank 1..N.
    """
    frames = []
    for profile in profiles:
        result = score_profile(
            candidates, profile,
            feature_names=feature_names,
            top_k=top_k * 3 if dedupe_players else top_k,  # over-fetch then dedup back to top_k
            min_similarity=min_similarity,
        )
        if not result.empty:
            frames.append(result)
            logger.info(
                "  %s: top similarity = %.3f (%s)",
                profile.key,
                result["similarity"].iloc[0],
                result["player"].iloc[0] if "player" in result.columns else "?",
            )
    if not frames:
        return pd.DataFrame()
    matches = pd.concat(frames, ignore_index=True)

    if dedupe_players and "player" in matches.columns:
        best_profile = (
            matches.sort_values("similarity", ascending=False)
                   .drop_duplicates(subset="player", keep="first")
        )
        matches = matches.merge(
            best_profile[["player", "profile_key"]].rename(columns={"profile_key": "_best"}),
            on="player", how="left",
        )
        matches = matches[matches["profile_key"] == matches["_best"]].drop(columns="_best")

        re_ranked = []
        for _, group in matches.groupby("profile_key", sort=False):
            group = group.sort_values("similarity", ascending=False).head(top_k).copy()
            group["rank"] = range(1, len(group) + 1)
            re_ranked.append(group)
        matches = pd.concat(re_ranked, ignore_index=True) if re_ranked else matches

    return matches


# ---------------------------------------------------------------------------
# Verification helpers (manual review pre-publishing — brief §5.5)
# ---------------------------------------------------------------------------


def attach_verification_urls(matches: pd.DataFrame) -> pd.DataFrame:
    """Add TFmkt + FBref profile URLs for one-click manual verification.

    The whole top-K list goes through human eyeball check before
    publication. Per brief §5.5: any candidate that fails the check is
    REMOVED, not replaced. Smaller honest list beats longer suspect list.
    """
    out = matches.copy()
    if "tfmkt_id" in out.columns:
        out["tfmkt_url"] = out["tfmkt_id"].apply(
            lambda i: f"https://www.transfermarkt.com/_/profil/spieler/{int(i)}"
            if pd.notna(i) else None
        )
    if "player" in out.columns:
        out["fbref_search_url"] = out["player"].apply(
            lambda n: f"https://fbref.com/en/search/search.fcgi?search={n.replace(' ', '+')}"
            if pd.notna(n) else None
        )
    return out


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidates", type=str,
        default=str(PROCESSED_DIR / "scout_candidates.parquet"),
    )
    parser.add_argument(
        "--profiles", type=str,
        default=str(CONFIG_DIR / "scout_profiles.yaml"),
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--min-similarity", type=float, default=0.0,
                        help="Drop candidates below this cosine similarity "
                             "(default 0.0 = no anti-similar rows; 0.3 starves profiles)")
    parser.add_argument("--no-dedupe", action="store_true",
                        help="Disable per-player best-profile dedup")
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "scout_matches.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    candidates = pd.read_parquet(args.candidates)
    profiles = load_profiles(Path(args.profiles))
    if not profiles:
        logger.warning(
            "No profiles defined yet (scout_profiles.yaml is empty). "
            "Add profile vectors per brief §5.2 and re-run."
        )
        return 0

    matches = score_all_profiles(
        candidates, profiles,
        top_k=args.top_k,
        min_similarity=args.min_similarity,
        dedupe_players=not args.no_dedupe,
    )
    if matches.empty:
        logger.warning("No matches produced — check candidate pool + profile vectors.")
        return 2

    matches = attach_verification_urls(matches)
    write_parquet(matches, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
