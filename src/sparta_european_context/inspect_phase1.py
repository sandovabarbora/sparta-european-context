"""Phase 1 outputs inspector.

After fetch-all completes, run this to get a one-screen summary of what
landed on disk: row counts per parquet, corpus coverage, missing clubs,
data freshness. Useful before kicking off Phase 2.

Usage:
    uv run python -m sparta_european_context.inspect_phase1
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

from sparta_european_context.config import PROCESSED_DIR, configure_logging
from sparta_european_context.fetch_teams import load_corpus
from sparta_european_context.utils import normalize_club

logger = logging.getLogger(__name__)


EXPECTED_OUTPUTS = {
    "team_stats_raw.parquet": "team season stats (Atlas corpus, 6 stat types)",
    "elo_snapshot.parquet": "ClubElo current ratings",
    "players_fbref.parquet": "player season stats (Scout corpus)",
    "players_tfmkt.parquet": "Transfermarkt market values",
}


def _file_summary(path: Path) -> str:
    if not path.exists():
        return f"  ⨯ {path.name:32s}  MISSING"
    df = pd.read_parquet(path)
    size_kb = path.stat().st_size / 1024
    return f"  ✓ {path.name:32s}  {len(df):>6} rows × {len(df.columns):>3} cols  ({size_kb:.1f} KB)"


def report_team_coverage() -> None:
    """How many corpus clubs landed in team_stats_raw?"""
    path = PROCESSED_DIR / "team_stats_raw.parquet"
    if not path.exists():
        print(f"  (team_stats_raw.parquet missing — skip coverage report)")
        return

    df = pd.read_parquet(path)
    clubs = load_corpus()
    by_key = {c.fbref_key: c for c in clubs}

    team_col = next((c for c in df.columns if c.lower() == "team"), None)
    if team_col is None:
        print("  (no 'team' column in team_stats_raw — schema unexpected)")
        return

    df["__key"] = df[team_col].astype(str).map(normalize_club)
    matched = df[df["__key"].isin(by_key)]
    matched_clubs = matched["__key"].nunique()
    missing = [c.display_name for c in clubs if c.fbref_key not in matched["__key"].unique()]

    print(f"\nCorpus coverage: {matched_clubs} / {len(clubs)} clubs found in team_stats_raw")
    if missing:
        print(f"Missing ({len(missing)}):")
        for name in missing:
            print(f"    - {name}")


def report_per_cohort() -> None:
    """Sanity-check that Sparta + key cohorts are present."""
    path = PROCESSED_DIR / "team_stats_raw.parquet"
    if not path.exists():
        return
    df = pd.read_parquet(path)
    if "__cohort" not in df.columns or "__display_name" not in df.columns:
        return
    in_corpus = df[df["__in_corpus"] == True]  # noqa: E712
    by_cohort = in_corpus.groupby("__cohort")["__display_name"].nunique().sort_values(ascending=False)
    print("\nClubs by cohort:")
    for cohort, n in by_cohort.items():
        print(f"    {cohort:24s} {n}")

    sparta = in_corpus[in_corpus["__display_name"] == "Sparta Praha"]
    if not sparta.empty:
        stat_types = sparta["__stat_type"].unique()
        print(f"\nSparta Praha stat coverage: {sorted(stat_types)}")
    else:
        print("\n  ⨯ Sparta Praha NOT in team_stats_raw — investigate fetch_teams output")


def main(argv: list[str] | None = None) -> int:
    configure_logging()

    print(f"\n=== Phase 1 outputs in {PROCESSED_DIR} ===\n")
    for fname, desc in EXPECTED_OUTPUTS.items():
        print(_file_summary(PROCESSED_DIR / fname))
        print(f"    {desc}")

    report_team_coverage()
    report_per_cohort()
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
