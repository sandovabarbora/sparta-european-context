"""Phase 3 — build the Scout candidate corpus from FBref + Transfermarkt.

Inputs:
    data/processed/players_fbref.parquet    (FBref per-player season stats)
    data/processed/players_tfmkt.parquet    (Transfermarkt market values + ages)
    config/scout_leagues.yaml                (filter thresholds, league reliability)

Steps:
    1. Join FBref player rows ↔ TFmkt rows on (normalized name, club, league)
    2. Apply age + market value + minutes filters
    3. Per-position z-score within the filtered pool
    4. Output enriched candidate frame for downstream similarity scoring

Why per-position z-scores:
    A CM with 8 progressive passes per 90 is league-average; the same
    number for a CB is exceptional. Comparing across positions on raw
    stats produces nonsense recommendations.

Output:
    data/processed/scout_candidates.parquet
        columns: player, position, position_group, club, league, age,
                 market_value_eur, minutes_2024_25, <raw features>,
                 <z-scored features per position>
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import yaml

from sparta_european_context.config import (
    CONFIG_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.fetch_teams import _flatten_columns
from sparta_european_context.fetch_transfermarkt import enrich_fbref_with_tfmkt
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)

# FBref position codes are 2-letter (GK, DF, MF, FW). Some players have
# secondary positions "MF,FW" — we keep the first as the primary group for
# z-scoring.
POSITION_GROUPS: tuple[str, ...] = ("GK", "DF", "MF", "FW")

# Default features used for candidate similarity (per-player level).
# Player-level FBref stat types soccerdata 1.9.0 exposes: standard, keeper,
# shooting, playing_time, misc. Same restriction as team-level.
PLAYER_FEATURES: tuple[str, ...] = (
    "minutes_per90",
    "goals_per90",
    "assists_per90",
    "shots_per90",
    "sot_pct",
    "cards_per90",
    "fouls_per90",
    "aerials_won_pct",   # if available in misc, else NaN
)


# ---------------------------------------------------------------------------
# Filter config
# ---------------------------------------------------------------------------


def load_filters(path: Path | None = None) -> dict:
    """Load age / value / minutes filters from scout_leagues.yaml."""
    path = path or (CONFIG_DIR / "scout_leagues.yaml")
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh).get("filters", {})


# ---------------------------------------------------------------------------
# FBref player frame reshape
# ---------------------------------------------------------------------------


def extract_player_features(player_stats_long: pd.DataFrame) -> pd.DataFrame:
    """Pivot soccerdata's long-format player frame to per-player feature rows.

    Same logic as atlas_features.extract_fbref_features but for player
    granularity. Handles soccerdata's MultiIndex columns via _flatten_columns.
    """
    if player_stats_long.empty:
        return pd.DataFrame()

    # The fetch_players write path already calls _flatten_columns per frame
    # in the same pattern as fetch_teams, but if it didn't (older parquet),
    # do it defensively here.
    if isinstance(player_stats_long.columns, pd.MultiIndex):
        player_stats_long = _flatten_columns(player_stats_long.copy())

    name_col = next(
        (c for c in player_stats_long.columns
         if str(c).lower() in ("player", "name")), None,
    )
    if name_col is None:
        logger.error("No player/name column in player frame; cols=%s",
                     list(player_stats_long.columns)[:10])
        return pd.DataFrame()

    # Split by stat type, join back on (player, team, league, season)
    by_stat = {
        stat: g.set_index([name_col, "team", "__league", "__season"])
        if all(c in g.columns for c in (name_col, "team", "__league", "__season"))
        else g
        for stat, g in player_stats_long.groupby("__stat_type")
    }
    std = by_stat.get("standard", pd.DataFrame())
    shoot = by_stat.get("shooting", pd.DataFrame())
    misc = by_stat.get("misc", pd.DataFrame())
    if std.empty:
        logger.error("Player 'standard' stat type missing — cannot proceed.")
        return pd.DataFrame()

    rows = []
    for key, std_row in std.iterrows():
        player, team, league, season = key
        shoot_row = shoot.loc[key] if key in shoot.index else pd.Series(dtype=object)
        misc_row = misc.loc[key] if key in misc.index else pd.Series(dtype=object)

        n90 = _first_present(std_row, ("Playing Time_90s", "90s", "Min"), default=0.0)
        if not n90 or pd.isna(n90):
            continue
        try:
            n90 = float(n90)
        except (TypeError, ValueError):
            continue
        if n90 <= 0:
            continue

        pos = _first_present(std_row, ("pos", "position", "Pos"), default="")
        pos_group = _primary_position_group(pos)

        feats = {
            "player": player,
            "team": team,
            "league": league,
            "season": season,
            "position": pos,
            "position_group": pos_group,
            "minutes": _first_present(std_row, ("Playing Time_Min", "Min")) or n90 * 90,
            "minutes_per90": n90,
            "goals_per90": _safe_per90(std_row, ("Per 90 Minutes_Gls", "Performance_Gls"), n90),
            "assists_per90": _safe_per90(std_row, ("Per 90 Minutes_Ast", "Performance_Ast"), n90),
            "shots_per90": _safe_per90(shoot_row, ("Standard_Sh/90", "Standard_Sh"), n90),
            "sot_pct": _to_float(_first_present(shoot_row, ("Standard_SoT%",))),
            "cards_per90": (
                (_to_float(_first_present(std_row, ("Performance_CrdY",), 0)) +
                 _to_float(_first_present(std_row, ("Performance_CrdR",), 0))) / n90
            ),
            "fouls_per90": _safe_per90(misc_row, ("Performance_Fls", "fouls"), n90),
            "aerials_won_pct": _to_float(
                _first_present(misc_row, ("Aerial Duels_Won%", "aerials_won_pct"))
            ),
        }
        rows.append(feats)

    df = pd.DataFrame(rows)
    logger.info("Extracted FBref player features for %d (player, season) rows", len(df))
    return df


def _to_float(v) -> float:
    """Coerce arbitrary value to float, returning NaN if not parseable."""
    try:
        if v is None or v == "":
            return float("nan")
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _first_present(row: pd.Series, cols: tuple[str, ...], default=None):
    """Return first non-empty value from candidate column list."""
    for c in cols:
        if c in row.index:
            v = row[c]
            if pd.notna(v) and v != "":
                return v
    return default


def _safe_per90(row, cols: tuple[str, ...], n90: float) -> float:
    """Per-90 from either a pre-computed Per90 col, or raw total / n90."""
    # First try pre-computed (e.g. Per 90 Minutes_Gls)
    for c in cols:
        if "Per 90" in c and c in row.index and pd.notna(row[c]):
            return _to_float(row[c])
    # Fall back: raw total / n90
    for c in cols:
        if c in row.index and pd.notna(row[c]):
            try:
                return float(row[c]) / n90
            except (TypeError, ValueError):
                continue
    return float("nan")


def _primary_position_group(pos: str) -> str:
    """Reduce 'MF,FW' or 'CM,LW' to the primary group: GK/DF/MF/FW."""
    if not pos or pd.isna(pos):
        return ""
    primary = str(pos).split(",")[0].strip().upper()
    for grp in POSITION_GROUPS:
        if primary.startswith(grp[:2]):
            return grp
    # FBref-position abbreviations like CB/LB/RB → DF; CM/DM/AM/LM/RM → MF;
    # ST/CF/LW/RW → FW
    cb_like = {"CB", "LB", "RB", "WB", "FB"}
    mf_like = {"CM", "DM", "AM", "LM", "RM"}
    fw_like = {"ST", "CF", "LW", "RW", "SS"}
    if primary in cb_like:
        return "DF"
    if primary in mf_like:
        return "MF"
    if primary in fw_like:
        return "FW"
    if primary.startswith("GK"):
        return "GK"
    return ""


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------


def apply_filters(
    candidates: pd.DataFrame,
    filters: dict | None = None,
) -> pd.DataFrame:
    """Apply age / market_value / minutes filters from scout_leagues.yaml.

    Drops rows missing any required filter field — better to omit a candidate
    than to keep them when we don't know their age.
    """
    filters = filters or load_filters()
    before = len(candidates)
    out = candidates.copy()

    if "age" in out.columns and "min_age" in filters:
        out = out[out["age"].notna() & (out["age"] >= filters["min_age"])]
    if "age" in out.columns and "max_age" in filters:
        out = out[out["age"] <= filters["max_age"]]
    if "market_value_eur" in out.columns and "max_market_value_eur" in filters:
        out = out[
            out["market_value_eur"].notna()
            & (out["market_value_eur"] <= filters["max_market_value_eur"])
        ]
    if "minutes" in out.columns and "min_minutes_2024_25" in filters:
        out = out[out["minutes"].notna() & (out["minutes"] >= filters["min_minutes_2024_25"])]
    if "position_group" in out.columns and filters.get("positions"):
        out = out[out["position_group"].isin(filters["positions"])]

    logger.info("Filters: %d → %d candidates", before, len(out))
    return out


# ---------------------------------------------------------------------------
# Per-position z-scoring
# ---------------------------------------------------------------------------


def per_position_zscore(
    candidates: pd.DataFrame,
    features: Iterable[str] = PLAYER_FEATURES,
) -> pd.DataFrame:
    """Add ``<feature>_z`` columns z-scored WITHIN each position_group.

    A CM gets z-scored against other CMs, not against a global pool. The
    z-score reference is per-position so a Bundesliga CM and a Czech CM
    sit on the same per-feature scale.
    """
    out = candidates.copy()
    for feat in features:
        if feat not in out.columns:
            continue
        for grp in out["position_group"].unique():
            mask = out["position_group"] == grp
            if mask.sum() < 3:
                # Too few same-position rows to standardize meaningfully
                out.loc[mask, f"{feat}_z"] = 0.0
                continue
            vals = pd.to_numeric(out.loc[mask, feat], errors="coerce")
            mu = vals.mean()
            sd = vals.std(ddof=0)
            if sd == 0 or pd.isna(sd):
                out.loc[mask, f"{feat}_z"] = 0.0
            else:
                out.loc[mask, f"{feat}_z"] = (vals - mu) / sd
    return out


# ---------------------------------------------------------------------------
# Top-level driver
# ---------------------------------------------------------------------------


def build_candidates(
    players_fbref: pd.DataFrame,
    players_tfmkt: pd.DataFrame,
    filters: dict | None = None,
) -> pd.DataFrame:
    """End-to-end: FBref + TFmkt → filtered candidate pool with per-position z."""
    fb = extract_player_features(players_fbref)
    if fb.empty:
        raise ValueError("No FBref player features extracted — check input parquet.")

    enriched = enrich_fbref_with_tfmkt(
        fb, players_tfmkt, name_col="player", club_col="team", threshold=85,
    )
    filtered = apply_filters(enriched, filters=filters)
    z_scored = per_position_zscore(filtered)
    logger.info(
        "Scout corpus: %d candidates across %d positions",
        len(z_scored), z_scored["position_group"].nunique(),
    )
    return z_scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fbref", type=str,
        default=str(PROCESSED_DIR / "players_fbref.parquet"),
    )
    parser.add_argument(
        "--tfmkt", type=str,
        default=str(PROCESSED_DIR / "players_tfmkt.parquet"),
    )
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "scout_candidates.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    players_fbref = pd.read_parquet(args.fbref)
    players_tfmkt = pd.read_parquet(args.tfmkt)

    candidates = build_candidates(players_fbref, players_tfmkt)
    write_parquet(candidates, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
