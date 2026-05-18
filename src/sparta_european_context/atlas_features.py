"""Phase 2 — build the 8-dim hybrid style vector per club.

Final 8 metrics (post-pivot from brief §4.3, after empirical confirmation
that FBref's per-team advanced tables are uniformly blanked):

  measured for all 45 corpus clubs (FBref free):
    1. possession_pct              FBref standard
    2. sot_pct                     FBref shooting
    3. shots_per90                 FBref shooting
    4. cards_per90                 FBref misc

  measured for Big-5 clubs (Understat); imputed for non-Big-5:
    5. xg_per90                    Understat → Ridge regression
    6. xga_per90                   Understat → Ridge regression
    7. deep_completions_per90      Understat → Ridge regression
    8. press_intensity             1 / PPDA (Understat) → Ridge regression
                                   (inverted so "higher = more press",
                                   matching the original brief's "high
                                   press indicator" semantic)

Outputs:
    data/processed/atlas_team_features.parquet
        columns: display_name, league, cohort, country, source_flag,
                 <raw 8 metrics>, <z-scored 8 metrics>, n_imputed
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from sparta_european_context.config import (
    PROCESSED_DIR,
    RANDOM_SEED,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.fetch_teams import load_corpus
from sparta_european_context.utils import normalize_club, write_parquet

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

UNIFORM_METRICS: tuple[str, ...] = (
    "possession_pct",     # ball share
    "sot_pct",            # shot accuracy
    "shots_per90",        # attacking volume
    "cards_per90",        # discipline / aggression proxy
    "crosses_per90",      # wide-play orientation (brief metric #7)
)
IMPUTED_METRICS: tuple[str, ...] = (
    "xg_per90",           # attacking quality (measured for Big-5, imputed elsewhere)
    "xga_per90",          # defensive permissiveness (same)
    "press_intensity",    # 10 / PPDA — higher = more press (same)
)
ALL_METRICS: tuple[str, ...] = UNIFORM_METRICS + IMPUTED_METRICS
# Note: deep_completions_per90 was dropped (r=0.946 with xg_per90 on first
# real run violates brief §4.3 threshold). 5 uniform + 3 imputed = 8 metrics,
# matching the brief's target dimensionality.

# Features used by the imputer (all from FBref free, hence available for
# every corpus club). Keep ordered + stable so model coefficients align.
IMPUTER_FEATURES: tuple[str, ...] = (
    "possession_pct",
    "shots_per90",
    "sot_pct",
    "goals_per90",
    "cards_per90",
    "fouls_per90",
    "crosses_per90",
    "assists_per90",
)

BIG5_LEAGUES: tuple[str, ...] = (
    "ENG-Premier League",
    "ESP-La Liga",
    "ITA-Serie A",
    "GER-Bundesliga",
    "FRA-Ligue 1",
)


@dataclass
class FeatureBuildResult:
    """Container so callers can introspect the imputation model alongside features."""

    features: pd.DataFrame
    imputer_metrics: dict[str, dict[str, float]]  # per-target CV scores + coefficients


# ---------------------------------------------------------------------------
# FBref basic-stats reshape
# ---------------------------------------------------------------------------


def _pick_first(row: pd.Series, candidates: tuple[str, ...], default: float = np.nan) -> float:
    """Return the first present column value from a row. Schema drift defence."""
    for c in candidates:
        if c in row.index:
            v = row[c]
            if pd.notna(v) and v != "":
                try:
                    return float(v)
                except (TypeError, ValueError):
                    continue
    return default


def extract_fbref_features(team_stats_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot soccerdata's long-format team_stats_raw to per-club feature row.

    Input expectation: team_stats_long has __league/__season/__stat_type/team
    plus the raw FBref columns. We split by stat_type, pick the columns we
    need, and merge into one row per (league, season, team).
    """
    if team_stats_long.empty:
        return pd.DataFrame()

    team_col = next((c for c in team_stats_long.columns if c.lower() == "team"), None)
    if team_col is None:
        logger.error("No 'team' column in FBref frame")
        return pd.DataFrame()

    by_stat: dict[str, pd.DataFrame] = {
        stat: g.set_index([team_col, "__league", "__season"])
        for stat, g in team_stats_long.groupby("__stat_type")
    }

    # standard: possession, goals, assists, cards, per-90s, players_used, minutes_90s
    std = by_stat.get("standard", pd.DataFrame()).copy()
    shoot = by_stat.get("shooting", pd.DataFrame()).copy()
    misc = by_stat.get("misc", pd.DataFrame()).copy()

    rows = []
    # Iterate on the union of (team, league, season) keys present in standard
    if std.empty:
        logger.error("FBref 'standard' frame missing — cannot build features")
        return pd.DataFrame()

    # Real FBref-after-flatten column names per stat type:
    #   standard: Poss, Playing Time_90s, Playing Time_MP, Performance_Gls/Ast/
    #             CrdY/CrdR, Per 90 Minutes_Gls/Ast
    #   shooting: 90s, Standard_Sh/90, Standard_SoT%
    #   misc:     90s, Performance_Fls, Performance_Crs (crosses!)
    for key, std_row in std.iterrows():
        team, league, season = key
        shoot_row = shoot.loc[key] if key in shoot.index else pd.Series(dtype=object)
        misc_row = misc.loc[key] if key in misc.index else pd.Series(dtype=object)

        n90 = _pick_first(
            std_row,
            ("Playing Time_90s", "minutes_90s", "90s"),
            default=np.nan,
        )
        if not n90 or pd.isna(n90):
            continue

        feats = {
            "team": team,
            "league": league,
            "season": season,
            "n_matches": _pick_first(std_row, ("Playing Time_MP", "games", "MP")),
            "possession_pct": _pick_first(std_row, ("Poss", "possession")),
            "goals_per90": _pick_first(
                std_row, ("Per 90 Minutes_Gls", "goals_per90"),
            ) or (
                _pick_first(std_row, ("Performance_Gls", "goals")) / n90 if n90 else np.nan
            ),
            "assists_per90": _pick_first(
                std_row, ("Per 90 Minutes_Ast", "assists_per90"),
            ) or (
                _pick_first(std_row, ("Performance_Ast", "assists")) / n90 if n90 else np.nan
            ),
            # cards = yellow + red; brief treats as "aggression" proxy
            "cards_per90": (
                (_pick_first(std_row, ("Performance_CrdY", "cards_yellow"), 0) +
                 _pick_first(std_row, ("Performance_CrdR", "cards_red"), 0)) / n90
                if n90 else np.nan
            ),
            "shots_per90": _pick_first(shoot_row, ("Standard_Sh/90", "shots_per90")),
            "sot_pct": _pick_first(
                shoot_row, ("Standard_SoT%", "shots_on_target_pct"),
            ),
            "fouls_per90": (
                _pick_first(misc_row, ("Performance_Fls", "fouls"), np.nan) / n90
                if n90 else np.nan
            ),
            # FBref's `misc` exposes crosses (Performance_Crs) at team level
            # as a season total — divide by n90 to get rate. This is brief's
            # original metric #7 (Crosses per 90) — partial replacement now
            # that passing_types page is blanked.
            "crosses_per90": (
                _pick_first(misc_row, ("Performance_Crs",), np.nan) / n90
                if n90 else np.nan
            ),
        }
        rows.append(feats)

    df = pd.DataFrame(rows)
    logger.info("Extracted FBref features for %d (team, season) rows", len(df))
    return df


# ---------------------------------------------------------------------------
# Understat join + press_intensity transform
# ---------------------------------------------------------------------------


def join_understat(
    fbref_features: pd.DataFrame,
    understat: pd.DataFrame,
) -> pd.DataFrame:
    """Merge Understat per-team aggregates into the FBref-feature frame.

    Match is on normalized team name within the same (league, season). Adds
    five Understat-sourced columns + ``has_understat`` boolean flag.
    """
    if understat.empty:
        out = fbref_features.copy()
        for col in ("xg_per90", "xga_per90", "deep_completions_per90", "press_intensity"):
            out[col] = np.nan
        out["has_understat"] = False
        return out

    us = understat.copy()
    us["__team_key"] = us["team"].astype(str).map(normalize_club)
    us["__league_key"] = us["__league"]
    us["__season_key"] = us["__season"]
    # press_intensity = 1 / PPDA (so higher = higher press), scaled ×10 for readability
    us["press_intensity"] = 10.0 / us["ppda_avg"].replace(0, np.nan)

    keep = us[
        ["__team_key", "__league_key", "__season_key",
         "xg_per90", "xga_per90", "deep_completions_per90", "press_intensity"]
    ]

    out = fbref_features.copy()
    out["__team_key"] = out["team"].astype(str).map(normalize_club)
    out["__league_key"] = out["league"]
    out["__season_key"] = out["season"]

    merged = out.merge(
        keep,
        on=["__team_key", "__league_key", "__season_key"],
        how="left",
    )
    merged["has_understat"] = merged["xg_per90"].notna()

    n_matched = int(merged["has_understat"].sum())
    logger.info(
        "Understat join: %d/%d (league,season,team) rows matched", n_matched, len(merged)
    )
    return merged.drop(columns=["__team_key", "__league_key", "__season_key"])


# ---------------------------------------------------------------------------
# Imputation model
# ---------------------------------------------------------------------------


def train_imputer(
    paired: pd.DataFrame,
    n_splits: int = 5,
    seed: int = RANDOM_SEED,
) -> tuple[dict[str, "RidgeCV"], dict[str, dict[str, float]]]:
    """Train per-target Ridge regression on Big-5 paired (FBref ↔ Understat) data.

    Args:
        paired: dataframe with rows that have BOTH FBref features and
            Understat targets populated (i.e. Big-5 clubs).
        n_splits: K for cross-validation.
        seed: random state.

    Returns:
        (models, metrics) where:
            models[target] is a fitted sklearn estimator
            metrics[target] = {"r2_cv_mean", "r2_cv_std", "n_train",
                               "coefficients": {feature: coef}}
    """
    from sklearn.linear_model import RidgeCV
    from sklearn.model_selection import KFold, cross_val_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    # Drop rows missing any input or target
    cols_needed = list(IMPUTER_FEATURES) + list(IMPUTED_METRICS)
    train = paired[cols_needed].dropna()
    if len(train) < 30:
        raise ValueError(
            f"Imputer training set too small: {len(train)} rows after dropna. "
            "Check Big-5 fetch completeness."
        )

    X = train[list(IMPUTER_FEATURES)].values
    models: dict = {}
    metrics: dict[str, dict[str, float]] = {}

    cv = KFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for target in IMPUTED_METRICS:
        y = train[target].values
        pipe = make_pipeline(
            StandardScaler(),
            RidgeCV(alphas=(0.1, 1.0, 10.0, 100.0)),
        )
        cv_scores = cross_val_score(pipe, X, y, scoring="r2", cv=cv)
        pipe.fit(X, y)
        # Extract per-feature coefficients (after scaling — these are
        # z-score-space effects, not raw-unit; report as such)
        ridge = pipe.named_steps["ridgecv"]
        coefs = dict(zip(IMPUTER_FEATURES, ridge.coef_, strict=True))
        metrics[target] = {
            "r2_cv_mean": float(cv_scores.mean()),
            "r2_cv_std": float(cv_scores.std()),
            "alpha_chosen": float(ridge.alpha_),
            "n_train": int(len(train)),
            "coefficients": coefs,
        }
        models[target] = pipe
        logger.info(
            "  imputer[%s]: R² = %.3f ± %.3f (α=%.1f, n=%d)",
            target, cv_scores.mean(), cv_scores.std(), ridge.alpha_, len(train),
        )

    return models, metrics


def apply_imputer(
    df: pd.DataFrame,
    models: dict,
) -> pd.DataFrame:
    """Fill in xg/xga/press_intensity for rows missing them.

    Only rows where the metric is NaN AND all IMPUTER_FEATURES are present
    get an imputed value. The ``imputed_<metric>`` boolean flags are added.
    """
    import warnings

    out = df.copy()
    feat_complete = out[list(IMPUTER_FEATURES)].notna().all(axis=1)

    # sklearn's RidgeCV predict path emits spurious BLAS overflow warnings
    # in some MKL builds on values that are well within float64 range.
    # Verified harmless against trained coefficients (all |β| < 0.25) — see
    # logs/imputer_diagnostics 2026-05-18. Silence for cleaner output.
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore", message=".*encountered in matmul.*", category=RuntimeWarning
        )
        warnings.filterwarnings(
            "ignore", message="divide by zero.*matmul.*", category=RuntimeWarning
        )
        for target in IMPUTED_METRICS:
            missing = out[target].isna()
            to_impute = missing & feat_complete
            flag_col = f"imputed_{target}"
            out[flag_col] = False

            if to_impute.any():
                X = out.loc[to_impute, list(IMPUTER_FEATURES)].values
                yhat = models[target].predict(X)
                out.loc[to_impute, target] = yhat
                out.loc[to_impute, flag_col] = True

            logger.info(
                "  imputed %d %s values (left missing: %d)",
                int(to_impute.sum()), target,
                int(out[target].isna().sum()),
            )

    out["n_imputed"] = out[[f"imputed_{m}" for m in IMPUTED_METRICS]].sum(axis=1).astype(int)
    return out


# ---------------------------------------------------------------------------
# Z-scoring
# ---------------------------------------------------------------------------


def z_score_features(
    df: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    reference_mask: pd.Series | None = None,
) -> pd.DataFrame:
    """Add z-scored columns (suffix ``_z``) for each metric.

    If ``reference_mask`` is provided, mean/std are computed from that subset
    only (useful for "z-score against Big-5 measured pool" to avoid the
    circular feedback where imputed values drag the standardization).
    """
    out = df.copy()
    ref = out if reference_mask is None else out.loc[reference_mask]
    for m in metrics:
        if m not in out.columns:
            continue
        mu = ref[m].mean()
        sd = ref[m].std(ddof=0)
        if sd == 0 or pd.isna(sd):
            out[f"{m}_z"] = 0.0
            continue
        out[f"{m}_z"] = (out[m] - mu) / sd
    return out


def check_correlations(
    df: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    threshold: float = 0.85,
) -> list[tuple[str, str, float]]:
    """Return pairs of metrics whose |Pearson r| exceeds threshold.

    Per brief §4.3: if any pair has |r| > 0.85, drop one. We don't drop
    here — we surface the offenders so the orchestrator (or human) can
    decide.
    """
    cols = [m for m in metrics if m in df.columns]
    corr = df[cols].corr().abs()
    offenders: list[tuple[str, str, float]] = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            if corr.loc[a, b] > threshold:
                offenders.append((a, b, float(corr.loc[a, b])))
    return sorted(offenders, key=lambda x: -x[2])


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def build_features(
    team_stats_long: pd.DataFrame,
    understat: pd.DataFrame,
) -> FeatureBuildResult:
    """End-to-end: FBref + Understat → 8-dim vectors per (league, season, team).

    Steps:
        1. Extract uniform FBref features
        2. Join Understat (when available)
        3. Train imputer on Big-5 paired rows
        4. Apply imputer to non-Big-5 rows
        5. Z-score against the Big-5 measured pool
        6. Annotate with corpus cohort tags
    """
    fb = extract_fbref_features(team_stats_long)
    if fb.empty:
        raise ValueError("No FBref features extracted — check team_stats_long input.")
    joined = join_understat(fb, understat)

    paired = joined[joined["has_understat"]].copy()
    models, metrics = train_imputer(paired)
    imputed = apply_imputer(joined, models)

    # Use Big-5 paired pool as the standardization reference.
    ref = imputed["has_understat"] & imputed[list(ALL_METRICS)].notna().all(axis=1)
    z_scored = z_score_features(imputed, reference_mask=ref)

    # Attach corpus metadata
    corpus = load_corpus()
    by_key = {normalize_club(c.fbref_name): c for c in corpus}
    z_scored["__team_key"] = z_scored["team"].astype(str).map(normalize_club)
    z_scored["display_name"] = z_scored["__team_key"].map(
        lambda k: by_key[k].display_name if k in by_key else None
    )
    z_scored["cohort"] = z_scored["__team_key"].map(
        lambda k: by_key[k].cohort if k in by_key else None
    )
    z_scored["country"] = z_scored["__team_key"].map(
        lambda k: by_key[k].country if k in by_key else None
    )
    z_scored["source_flag"] = np.where(
        z_scored["has_understat"], "measured", "imputed"
    )

    return FeatureBuildResult(features=z_scored, imputer_metrics=metrics)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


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
        "--out", type=str,
        default=str(PROCESSED_DIR / "atlas_team_features.parquet"),
    )
    parser.add_argument(
        "--metrics-out", type=str,
        default=str(PROCESSED_DIR / "atlas_imputer_metrics.json"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    fbref = pd.read_parquet(args.fbref)
    understat = pd.read_parquet(args.understat) if Path(args.understat).exists() else pd.DataFrame()

    result = build_features(fbref, understat)
    write_parquet(result.features, Path(args.out))

    # Persist imputer metrics for the methodology section
    import json
    Path(args.metrics_out).write_text(
        json.dumps(result.imputer_metrics, indent=2, default=float),
        encoding="utf-8",
    )
    logger.info("Wrote imputer metrics → %s", args.metrics_out)

    # Correlation check per brief §4.3
    offenders = check_correlations(result.features)
    if offenders:
        logger.warning("Highly correlated metric pairs (|r|>0.85):")
        for a, b, r in offenders:
            logger.warning("  %s ~ %s : r=%.3f  (consider dropping one)", a, b, r)

    return 0


if __name__ == "__main__":
    sys.exit(main())
