"""Phase 1 — pull a current ClubElo snapshot for every Atlas corpus club.

ClubElo is a free public dataset of club-strength Elo ratings, updated daily.
We use it as an orthogonal sanity check on the Atlas clusters: when style
neighbours have wildly different Elos, that's a flag worth investigating.

API surface (per http://api.clubelo.com):
    GET https://api.clubelo.com/<club>
    returns CSV with columns: Club, Country, Level, Elo, From, To
    one row per Elo interval; the *last* row is the current rating.

Output:
    data/processed/elo_snapshot.parquet
        columns: display_name, clubelo_name, elo, elo_rank, fetched_at, error
"""

from __future__ import annotations

import argparse
import datetime as dt
import io
import logging
import sys
from pathlib import Path

import pandas as pd
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

from sparta_european_context.config import (
    CLUBELO_SLEEP_SECONDS,
    PROCESSED_DIR,
    USER_AGENT,
    configure_logging,
    ensure_dirs,
)
from sparta_european_context.fetch_teams import load_corpus
from sparta_european_context.utils import iter_with_progress, polite_sleep, write_parquet

logger = logging.getLogger(__name__)

CLUBELO_BASE: str = "https://api.clubelo.com"


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=2, min=2, max=20),
)
def _get_csv(url: str) -> str:
    """GET a ClubElo CSV with retry on transient HTTP errors."""
    response = requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=30)
    response.raise_for_status()
    return response.text


def fetch_current_elo(clubelo_name: str) -> float | None:
    """Return today's Elo for ``clubelo_name`` or None on failure.

    ClubElo returns a long history; the row whose 'To' is 9999-12-31 is the
    open-ended current interval. We tail and parse just that row.
    """
    url = f"{CLUBELO_BASE}/{clubelo_name}"
    try:
        csv = _get_csv(url)
    except requests.HTTPError as exc:
        logger.warning("  %s: HTTP %s", clubelo_name, exc.response.status_code)
        return None
    except Exception as exc:  # noqa: BLE001
        logger.warning("  %s: %s", clubelo_name, exc)
        return None

    if not csv.strip():
        logger.warning("  %s: empty response", clubelo_name)
        return None

    df = pd.read_csv(io.StringIO(csv))
    if df.empty or "Elo" not in df.columns:
        logger.warning("  %s: CSV missing 'Elo' column", clubelo_name)
        return None

    # ClubElo dates 'To' = 9999-12-31 for the open interval.
    current = df.iloc[-1]
    try:
        return float(current["Elo"])
    except (TypeError, ValueError):
        return None


def fetch_all_elo() -> pd.DataFrame:
    """Snapshot Elo for every corpus club. Polite, sequential."""
    clubs = load_corpus()
    now = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")

    records: list[dict] = []
    for club in iter_with_progress(clubs, desc="clubelo", total=len(clubs)):
        elo = fetch_current_elo(club.clubelo_name)
        records.append(
            {
                "display_name": club.display_name,
                "clubelo_name": club.clubelo_name,
                "elo": elo,
                "fetched_at": now,
                "error": None if elo is not None else "fetch_failed_or_unknown_name",
            }
        )
        polite_sleep(CLUBELO_SLEEP_SECONDS)

    df = pd.DataFrame.from_records(records)
    # Add a rank so the analyst can eyeball ordering at a glance.
    df["elo_rank"] = df["elo"].rank(method="min", ascending=False).astype("Int64")
    df = df.sort_values("elo", ascending=False, na_position="last").reset_index(drop=True)

    n_ok = int(df["elo"].notna().sum())
    logger.info("ClubElo snapshot: %d/%d clubs resolved", n_ok, len(df))
    return df


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=str,
        default=str(PROCESSED_DIR / "elo_snapshot.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()

    df = fetch_all_elo()
    if df.empty:
        logger.error("Nothing to write.")
        return 2
    write_parquet(df, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
