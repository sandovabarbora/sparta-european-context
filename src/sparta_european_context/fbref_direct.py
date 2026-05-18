"""Direct FBref scraper for team-season stats soccerdata 1.9.0 doesn't expose.

Why this exists:
    soccerdata 1.9.0's ``read_team_season_stats`` only exposes 5 stat types
    (standard, keeper, shooting, playing_time, misc). The brief requires
    passing, passing_types, defense, possession at team-season level for
    the Atlas's eight stylistic metrics. The brief §10 + §15 authorize
    direct scraping as the fallback path.

Design:
    We *piggyback* on soccerdata's ``FBref.get()`` as the HTTP transport —
    it already handles Cloudflare's TLS-fingerprint check, has built-in
    retry-with-session-reset, and writes to soccerdata's standard cache
    directory. We layer our own HTML parser on top for the missing pages.

URL pattern (verified manually against several leagues 2026-05-18):
    https://fbref.com/en/comps/{comp_id}/{season}/{page}/{season}-{slug}-Stats

Table IDs in the returned HTML:
    id="stats_squads_{page}_for"      (team's own stats)
    id="stats_squads_{page}_against"  (opponent stats — `vs Squad` table)

FBref hides most stat tables inside HTML comments (anti-scrape pattern);
we pull them out before parsing.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from bs4 import BeautifulSoup, Comment

from sparta_european_context.auth import authenticate_reader
from sparta_european_context.config import (
    PROCESSED_DIR,
    SEASON_CURRENT,
    SOCCERDATA_HOME,
    SOCCERDATA_LEAGUE_DICT,
    configure_logging,
    ensure_dirs,
)
from sparta_european_context.utils import iter_with_progress, write_parquet

logger = logging.getLogger(__name__)

FBREF_BASE: str = "https://fbref.com"

PageType = Literal["passing", "passing_types", "defense", "possession", "gca"]
ALL_PAGES: tuple[PageType, ...] = ("passing", "passing_types", "defense", "possession", "gca")

# soccerdata writes per-league cache under ~/soccerdata/data/FBref/.
# We reuse its convention: teams_<league>_<season-short>_<page>.html so
# `make clean-cache` wipes both.
FBREF_CACHE_DIR: Path = SOCCERDATA_HOME / "data" / "FBref"


def _league_url_fragment(league: str) -> tuple[str, str]:
    """Return (comp_id, comp_slug) for ``league`` from the merged dict."""
    with SOCCERDATA_LEAGUE_DICT.open(encoding="utf-8") as fh:
        merged = json.load(fh)
    if league in merged and "FBrefURL" in merged[league]:
        fragment = merged[league]["FBrefURL"].rstrip("/")
        if fragment.endswith("-Stats"):
            fragment = fragment[: -len("-Stats")]
        comp_id, slug = fragment.split("/", 1)
        return comp_id, slug

    big5 = {
        "ENG-Premier League": ("9", "Premier-League"),
        "ESP-La Liga": ("12", "La-Liga"),
        "ITA-Serie A": ("11", "Serie-A"),
        "GER-Bundesliga": ("20", "Bundesliga"),
        "FRA-Ligue 1": ("13", "Ligue-1"),
    }
    if league in big5:
        return big5[league]
    raise KeyError(f"No FBrefURL fragment for league {league!r}")


def _build_url(comp_id: str, season: str, page: str, slug: str) -> str:
    """Construct a stats-page URL."""
    return (
        f"{FBREF_BASE}/en/comps/{comp_id}/{season}/{page}/"
        f"{season}-{slug}-Stats"
    )


def _cache_path(league: str, season: str, page: str) -> Path:
    """Match soccerdata's cache filename convention for cohabitation."""
    # soccerdata uses the short-form season ("2425") in filenames.
    season_short = season.replace("-", "")[2:4] + season.replace("-", "")[-2:]
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", league)
    return FBREF_CACHE_DIR / f"teams_{safe}_{season_short}_{page}_direct.html"


def _http_get(url: str, cache: Path, no_cache: bool = False) -> str:
    """Borrow soccerdata's reader as the HTTP transport.

    A fresh ``tls_requests.Client`` gets 403'd by Cloudflare; soccerdata's
    session is warmed by its own init sequence and includes retry-with-
    session-reset. We get caching + politeness for free.
    """
    import soccerdata as sd

    # The reader needs a valid league/season to init — we pass the leagues
    # we care about and let it skip the actual stats parsing. The get() call
    # itself doesn't depend on which league/season we initialized with.
    reader = sd.FBref(
        leagues=["ENG-Premier League"],  # placeholder; .get() uses url directly
        seasons=["2024-2025"],
        no_cache=no_cache,
    )
    authenticate_reader(reader)
    cache.parent.mkdir(parents=True, exist_ok=True)
    buf = reader.get(url, cache, no_cache=no_cache)
    return buf.read().decode("utf-8", errors="replace")


def _find_team_stats_table(html: str, page: str) -> BeautifulSoup | None:
    """Extract the ``stats_squads_<page>_for`` table from a FBref page.

    FBref hides most stat tables inside HTML comments. We check the raw DOM
    first, then walk the comments and re-parse if needed.
    """
    soup = BeautifulSoup(html, "lxml")
    table_id = f"stats_squads_{page}_for"

    direct = soup.find("table", id=table_id)
    if direct is not None:
        return direct

    for comment in soup.find_all(string=lambda x: isinstance(x, Comment)):
        if table_id not in comment:
            continue
        inner = BeautifulSoup(comment, "lxml")
        match = inner.find("table", id=table_id)
        if match is not None:
            return match
    return None


def _table_to_dataframe(table: BeautifulSoup) -> pd.DataFrame:
    """Parse FBref's stats table into a flat DataFrame using data-stat keys.

    FBref puts the machine-readable column name on the ``data-stat``
    attribute of each cell. That's stable across FBref releases — much more
    reliable than reading the multi-level visual headers.
    """
    rows: list[dict] = []
    tbody = table.find("tbody")
    if tbody is None:
        return pd.DataFrame()

    for tr in tbody.find_all("tr"):
        if tr.get("class") and "thead" in tr.get("class"):
            continue
        row: dict = {}
        for cell in tr.find_all(["th", "td"]):
            stat = cell.get("data-stat")
            if not stat:
                continue
            text = cell.get_text(strip=True)
            row[stat] = text
        if row:
            rows.append(row)
    return pd.DataFrame(rows)


def _coerce_numeric(df: pd.DataFrame, skip: tuple[str, ...] = ("team", "comp_level")) -> pd.DataFrame:
    """Numeric coercion with comma + percent handling."""
    for col in df.columns:
        if col in skip:
            continue
        s = df[col].astype(str).str.replace(",", "", regex=False).str.replace("%", "", regex=False)
        coerced = pd.to_numeric(s, errors="coerce")
        if coerced.notna().sum() > 0:
            df[col] = coerced
    return df


def fetch_team_page(
    league: str,
    season: str = SEASON_CURRENT,
    page: PageType = "passing",
    no_cache: bool = False,
) -> pd.DataFrame:
    """Top-level: fetch one (league, season, page) team-season stats table."""
    try:
        comp_id, slug = _league_url_fragment(league)
    except KeyError as exc:
        logger.warning("  skip %s: %s", league, exc)
        return pd.DataFrame()

    url = _build_url(comp_id, season, page, slug)
    cache = _cache_path(league, season, page)

    try:
        html = _http_get(url, cache, no_cache=no_cache)
    except Exception as exc:  # noqa: BLE001
        logger.warning("  HTTP error %s %s: %s", league, page, exc)
        return pd.DataFrame()

    table = _find_team_stats_table(html, page)
    if table is None:
        logger.warning(
            "  no 'stats_squads_%s_for' table at %s/%s/%s", page, league, season, page
        )
        return pd.DataFrame()

    df = _table_to_dataframe(table)
    if df.empty:
        return df

    df = _coerce_numeric(df)
    df["__league"] = league
    df["__season"] = season
    df["__page"] = page
    df["__source"] = "fbref_direct"
    logger.info("  ok %s/%s/%s → %d rows", league, season, page, len(df))
    return df


def fetch_all_team_pages(
    leagues: list[str],
    season: str = SEASON_CURRENT,
    pages: tuple[PageType, ...] = ALL_PAGES,
    no_cache: bool = False,
) -> pd.DataFrame:
    """Walk leagues × pages."""
    frames: list[pd.DataFrame] = []
    for league in iter_with_progress(leagues, desc="fbref-direct leagues", total=len(leagues)):
        for page in pages:
            df = fetch_team_page(league, season=season, page=page, no_cache=no_cache)
            if not df.empty:
                frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True, sort=False)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    import yaml

    from sparta_european_context.config import CONFIG_DIR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--leagues", type=str, default=None,
        help="Comma-separated league keys (default: corpus leagues).",
    )
    parser.add_argument("--season", type=str, default=SEASON_CURRENT)
    parser.add_argument(
        "--pages", type=str, default=",".join(ALL_PAGES),
        help="Comma-separated page types.",
    )
    parser.add_argument("--no-cache", action="store_true", help="Bypass cache.")
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "team_stats_extended.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()

    if args.leagues:
        leagues = [s.strip() for s in args.leagues.split(",") if s.strip()]
    else:
        with (CONFIG_DIR / "corpus_clubs.yaml").open(encoding="utf-8") as fh:
            corpus = yaml.safe_load(fh)
        leagues = sorted({c["league"] for c in corpus["clubs"]})

    pages = tuple(p.strip() for p in args.pages.split(",") if p.strip())
    df = fetch_all_team_pages(leagues, season=args.season, pages=pages, no_cache=args.no_cache)
    if df.empty:
        logger.error("Aborting — no rows fetched.")
        return 2
    write_parquet(df, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
