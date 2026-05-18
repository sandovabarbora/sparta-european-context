"""Phase 2.5 — discriminator analysis: what separates CL advancers from eliminees?

Why this exists:
    The base Atlas shows Sparta in a stylistic cluster with Arsenal,
    Dortmund, Atalanta, Inter, Man City — top European attackers. But
    Sparta finished 31st of 36 in the CL 2024/25 League Phase while
    those clubs all advanced. **So style alone is not the explanation.**

    This module asks: across our 8 public-data style metrics, which (if
    any) systematically separate the 24 advancing CL clubs from the 12
    eliminated ones? Where does Sparta sit on those metrics?

    The expected finding is a *small* one — public data is unlikely to
    cleanly predict CL outcome (resources, injuries, draw luck, in-game
    coaching matter more). That negative-result IS the methodological
    hook: "here's what the public layer can and cannot tell you; the
    rest needs your internal data."

Output:
    data/processed/cl_discriminators.parquet
        per metric: advanced_mean, eliminated_mean, cohens_d, p_value,
        sparta_value, sparta_pctile_in_advanced, sparta_pctile_in_eliminated
    data/processed/cl_outcome_groups.parquet
        per-club: cl_lp_position, outcome_group ("advanced" | "eliminated")
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from sparta_european_context.atlas_features import ALL_METRICS
from sparta_european_context.config import (
    CONFIG_DIR,
    PROCESSED_DIR,
    configure_logging,
    ensure_dirs,
)
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)

SPARTA_KEY: str = "Sparta Praha"


# ---------------------------------------------------------------------------
# Outcome loading
# ---------------------------------------------------------------------------


def load_outcomes(path: Path | None = None) -> tuple[dict[str, int], int]:
    """Read the CL outcomes config. Returns (positions, advanced_cutoff)."""
    path = path or (CONFIG_DIR / "cl_2024_25_outcomes.yaml")
    with Path(path).open(encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    positions: dict[str, int] = dict(raw["positions"])
    cutoff = int(raw.get("meta", {}).get("advanced_cutoff", 24))
    logger.info("CL outcomes: %d clubs, advanced cutoff = position %d",
                len(positions), cutoff)
    return positions, cutoff


def annotate_features(
    features: pd.DataFrame,
    positions: dict[str, int],
    cutoff: int,
) -> pd.DataFrame:
    """Add cl_lp_position + outcome_group columns to the features frame.

    Only CL_league_phase corpus clubs get a position; everyone else gets
    NaN / "other".
    """
    out = features.copy()
    out["cl_lp_position"] = out["display_name"].map(positions).astype("Int64")
    out["outcome_group"] = "other"
    advanced_mask = out["cl_lp_position"].notna() & (out["cl_lp_position"] <= cutoff)
    eliminated_mask = out["cl_lp_position"].notna() & (out["cl_lp_position"] > cutoff)
    out.loc[advanced_mask, "outcome_group"] = "advanced"
    out.loc[eliminated_mask, "outcome_group"] = "eliminated"
    logger.info(
        "Outcome groups: advanced=%d, eliminated=%d, other=%d",
        advanced_mask.sum(), eliminated_mask.sum(),
        (~advanced_mask & ~eliminated_mask).sum(),
    )
    return out


# ---------------------------------------------------------------------------
# Discriminator stats
# ---------------------------------------------------------------------------


def cohens_d(a: pd.Series, b: pd.Series) -> float:
    """Pooled-std effect size between two groups. |d|>0.5 = medium, >0.8 = large."""
    a = a.dropna().astype(float).values
    b = b.dropna().astype(float).values
    if len(a) < 2 or len(b) < 2:
        return float("nan")
    n_a, n_b = len(a), len(b)
    var_a, var_b = a.var(ddof=1), b.var(ddof=1)
    pooled_sd = np.sqrt(((n_a - 1) * var_a + (n_b - 1) * var_b) / (n_a + n_b - 2))
    if pooled_sd == 0:
        return float("nan")
    return float((a.mean() - b.mean()) / pooled_sd)


def mann_whitney_p(a: pd.Series, b: pd.Series) -> float:
    """Non-parametric two-sided test. Robust to small N and outliers."""
    from scipy.stats import mannwhitneyu

    a = a.dropna().astype(float).values
    b = b.dropna().astype(float).values
    if len(a) < 3 or len(b) < 3:
        return float("nan")
    try:
        return float(mannwhitneyu(a, b, alternative="two-sided").pvalue)
    except ValueError:
        return float("nan")


def percentile_in(value: float, pool: pd.Series) -> float:
    """Where does ``value`` rank as a percentile within ``pool`` (0-100)?"""
    if pd.isna(value):
        return float("nan")
    pool = pool.dropna().astype(float).values
    if len(pool) == 0:
        return float("nan")
    return float((pool < value).sum() / len(pool) * 100)


def compute_discriminators(
    annotated: pd.DataFrame,
    metrics: tuple[str, ...] = ALL_METRICS,
    focus_team: str = SPARTA_KEY,
) -> pd.DataFrame:
    """Compute per-metric separability of advanced vs eliminated CL clubs.

    Returns a frame ordered by |Cohen's d| descending so the strongest
    discriminators float to the top of the methodology section.
    """
    adv = annotated[annotated["outcome_group"] == "advanced"]
    elim = annotated[annotated["outcome_group"] == "eliminated"]
    focus_row = annotated[annotated["display_name"] == focus_team]
    if focus_row.empty:
        logger.warning("Focus team %s not found in annotated frame", focus_team)

    rows = []
    for metric in metrics:
        if metric not in annotated.columns:
            continue
        adv_vals = adv[metric]
        elim_vals = elim[metric]
        d = cohens_d(adv_vals, elim_vals)
        p = mann_whitney_p(adv_vals, elim_vals)
        focus_value = float(focus_row[metric].iloc[0]) if not focus_row.empty else float("nan")
        rows.append({
            "metric": metric,
            "advanced_mean": float(adv_vals.mean()),
            "advanced_std": float(adv_vals.std()),
            "eliminated_mean": float(elim_vals.mean()),
            "eliminated_std": float(elim_vals.std()),
            "delta_mean": float(adv_vals.mean() - elim_vals.mean()),
            "cohens_d": d,
            "abs_cohens_d": abs(d) if not pd.isna(d) else float("nan"),
            "mann_whitney_p": p,
            "n_advanced": int(adv_vals.notna().sum()),
            "n_eliminated": int(elim_vals.notna().sum()),
            "sparta_value": focus_value,
            "sparta_pctile_in_advanced": percentile_in(focus_value, adv_vals),
            "sparta_pctile_in_eliminated": percentile_in(focus_value, elim_vals),
        })

    df = pd.DataFrame(rows).sort_values("abs_cohens_d", ascending=False).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# Narrative synthesis
# ---------------------------------------------------------------------------


def describe_top_discriminators(
    disc: pd.DataFrame,
    n: int = 3,
) -> list[dict]:
    """Pull out the top-n discriminating metrics with a structured summary.

    Caller (the renderer) uses these to compose the exec-summary hook copy.
    """
    out = []
    for _, row in disc.head(n).iterrows():
        out.append({
            "metric": row["metric"],
            "cohens_d": row["cohens_d"],
            "mann_whitney_p": row["mann_whitney_p"],
            "advanced_mean": row["advanced_mean"],
            "eliminated_mean": row["eliminated_mean"],
            "sparta_value": row["sparta_value"],
            "sparta_pctile_in_advanced": row["sparta_pctile_in_advanced"],
            "sparta_pctile_in_eliminated": row["sparta_pctile_in_eliminated"],
            "sparta_on_advanced_side": (
                row["sparta_pctile_in_advanced"] >= 50
                if not pd.isna(row["sparta_pctile_in_advanced"]) else None
            ),
        })
    return out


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
        "--out-disc", type=str,
        default=str(PROCESSED_DIR / "cl_discriminators.parquet"),
    )
    parser.add_argument(
        "--out-groups", type=str,
        default=str(PROCESSED_DIR / "cl_outcome_groups.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()

    features = pd.read_parquet(args.features)
    positions, cutoff = load_outcomes()
    annotated = annotate_features(features, positions, cutoff)
    disc = compute_discriminators(annotated)

    write_parquet(
        annotated[["display_name", "league", "season", "cl_lp_position",
                   "outcome_group"]].dropna(subset=["cl_lp_position"]),
        Path(args.out_groups),
    )
    write_parquet(disc, Path(args.out_disc))

    # Friendly stdout summary
    print("\nTop 3 discriminators (advanced vs eliminated CL LP clubs):")
    for _, r in disc.head(3).iterrows():
        print(
            f"  {r['metric']:24s}  "
            f"d={r['cohens_d']:+.2f}  "
            f"p={r['mann_whitney_p']:.3f}  "
            f"adv={r['advanced_mean']:.2f}  "
            f"elim={r['eliminated_mean']:.2f}  "
            f"sparta={r['sparta_value']:.2f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
