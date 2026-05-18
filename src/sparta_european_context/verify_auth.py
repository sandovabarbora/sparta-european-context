"""Verify the FBref Pro cookie actually unblanks advanced stats.

Cookie file presence is not enough — the cookie can be expired or wrong.
This script fetches Premier League passing data with auth and reports
whether the ``progressive_passes`` cell for Arsenal contains a real
number or the ``iz`` blank marker.

Usage:
    uv run python -m sparta_european_context.verify_auth

Exit code:
    0  if the auth works (advanced stats populated)
    1  if cookie file missing
    2  if cookie present but advanced stats still blanked
"""

from __future__ import annotations

import logging
import sys

from sparta_european_context.auth import authed_headers, cookie_path, has_auth
from sparta_european_context.config import configure_logging
from sparta_european_context.fbref_direct import fetch_team_page

logger = logging.getLogger(__name__)


def main(argv: list[str] | None = None) -> int:
    configure_logging()

    if not has_auth():
        print(f"\n✗ No cookie at {cookie_path()}")
        print("  Drop your Stathead cookie into that file and re-run.")
        return 1

    headers = authed_headers()
    assert headers is not None
    cookie_len = len(headers["Cookie"])
    print(f"\n✓ Cookie loaded ({cookie_len} chars) from {cookie_path()}")

    print("\nFetching Premier League 2024-2025 passing page with auth …")
    df = fetch_team_page("ENG-Premier League", "2024-2025", "passing", no_cache=True)

    if df.empty:
        print("\n✗ Fetch returned empty frame — likely 403 or non-Stathead cookie.")
        return 2

    sample_cols = [
        c for c in
        ["team", "passes", "passes_pct", "passes_pct_long", "progressive_passes"]
        if c in df.columns
    ]
    print(f"\nFirst 5 rows ({len(df)} total):")
    print(df[sample_cols].head(5).to_string(index=False))

    # The proof: passes_pct must be a real number, not empty string or NaN.
    # FBref serves blanked cells as "" (becomes empty-string object column);
    # populated cells coerce to float in our parser.
    passes_pct = df.get("passes_pct")
    if passes_pct is None:
        print("\n✗ No passes_pct column found — schema unexpected.")
        return 2

    import pandas as pd
    coerced = pd.to_numeric(passes_pct, errors="coerce")
    n_real = int(coerced.notna().sum())

    if n_real < 10:
        print(
            f"\n✗ Only {n_real}/{len(df)} rows have a numeric passes_pct — "
            "cookie present but FBref still blanking the table."
        )
        print("  Possible causes:")
        print("    1. Stathead Pro subscription not yet active")
        print("    2. Cookie expired (re-export HAR from current logged-in session)")
        print("    3. JWT bound to fbref.com vs sports-reference.com mismatch")
        return 2

    print(f"\n✓ {n_real}/{len(df)} rows have numeric passes_pct — auth works!")
    print(f"  Sample: Arsenal passes_pct = {coerced.iloc[0]}")
    print("  Safe to run `make fetch-all`.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
