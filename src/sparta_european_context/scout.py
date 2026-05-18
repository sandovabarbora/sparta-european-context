"""Phase 3 orchestrator: corpus → similarity → matches.

What ``make scout`` runs. Reads the FBref + TFmkt parquets produced by
Phase 1, drives the corpus + similarity steps, writes the ranked matches.
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import pandas as pd

from sparta_european_context.config import (
    CONFIG_DIR,
    PROCESSED_DIR,
    configure_logging,
    ensure_dirs,
    set_seeds,
)
from sparta_european_context.scout_corpus import build_candidates
from sparta_european_context.scout_similarity import (
    attach_verification_urls,
    load_profiles,
    score_all_profiles,
)
from sparta_european_context.utils import write_parquet

logger = logging.getLogger(__name__)


def run_scout(
    fbref_path: Path,
    tfmkt_path: Path,
    profiles_path: Path = CONFIG_DIR / "scout_profiles.yaml",
    top_k: int = 10,
    out_dir: Path = PROCESSED_DIR,
) -> dict[str, Path]:
    """Drive the full Phase 3 pipeline."""
    players_fbref = pd.read_parquet(fbref_path)
    players_tfmkt = pd.read_parquet(tfmkt_path)

    candidates = build_candidates(players_fbref, players_tfmkt)
    cand_path = out_dir / "scout_candidates.parquet"
    write_parquet(candidates, cand_path)

    profiles = load_profiles(profiles_path)
    if not profiles:
        logger.warning(
            "scout_profiles.yaml is empty — pipeline halts at corpus. "
            "Populate profile target vectors per brief §5.2."
        )
        return {"candidates": cand_path, "matches": None}

    matches = score_all_profiles(candidates, profiles, top_k=top_k)
    matches_path = None
    if not matches.empty:
        matches = attach_verification_urls(matches)
        matches_path = out_dir / "scout_matches.parquet"
        write_parquet(matches, matches_path)

    return {"candidates": cand_path, "matches": matches_path}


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
        "--profiles", type=str,
        default=str(CONFIG_DIR / "scout_profiles.yaml"),
    )
    parser.add_argument("--top-k", type=int, default=10)
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()
    set_seeds()

    paths = run_scout(
        Path(args.fbref), Path(args.tfmkt),
        profiles_path=Path(args.profiles),
        top_k=args.top_k,
    )
    logger.info("Scout outputs:")
    for k, p in paths.items():
        logger.info("  %-12s %s", k, p if p else "(skipped — no profiles)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
