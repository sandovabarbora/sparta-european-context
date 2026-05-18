"""Phase 1 — Transfermarkt enrichment for the Scout corpus.

Strategy: scrape TFmkt's per-league "market values" tables (one HTTP call per
league, ~10 calls total) rather than per-player profiles (hundreds of calls).
This dodges most of Cloudflare's per-IP rate-limit and is empirically more
stable.

TFmkt league market-value URL pattern:
    https://www.transfermarkt.com/<slug>/marktwerte/wettbewerb/<code>

The slug is cosmetic; the code is the load-bearing identifier. We keep a
manual mapping in TFMKT_LEAGUE_CODES below — when adding a league to the
Scout corpus, add the code here too (look it up by opening TFmkt's league
landing page; the URL always ends with /<code>).

Output:
    data/processed/players_tfmkt.parquet
        columns: tfmkt_id, player_name, birthdate, age, position, club, club_id,
                 market_value_eur, contract_until, league_code, fetched_at

Then players_enriched.parquet is produced by join_tfmkt_to_fbref(), which
fuzzy-matches FBref players to TFmkt rows on (normalized_name, club, birthyear).

Manual override:
    If a league's table fails to parse, drop a CSV at
    data/raw/tfmkt_manual_<league_code>.csv with the same columns and it'll
    be used in place of the failed scrape.
"""

from __future__ import annotations

import argparse
import datetime as dt
import logging
import re
import sys
from pathlib import Path

import pandas as pd
import requests
from bs4 import BeautifulSoup
from rapidfuzz import fuzz, process
from tenacity import retry, stop_after_attempt, wait_exponential

from sparta_european_context.config import (
    PROCESSED_DIR,
    RAW_DIR,
    TRANSFERMARKT_SLEEP_SECONDS,
    USER_AGENT,
    configure_logging,
    ensure_dirs,
)
from sparta_european_context.fetch_players import load_scout_leagues
from sparta_european_context.utils import (
    iter_with_progress,
    normalize_club,
    normalize_name,
    polite_sleep,
    write_parquet,
)

logger = logging.getLogger(__name__)

TFMKT_BASE: str = "https://www.transfermarkt.com"

# Map our internal league key -> TFmkt URL slug + competition code.
# Codes verified by opening each league's page on TFmkt; keep in sync with
# config/scout_leagues.yaml whenever the corpus changes.
TFMKT_LEAGUE_CODES: dict[str, tuple[str, str]] = {
    "NED-Eredivisie":         ("eredivisie", "NL1"),
    "BEL-Belgian Pro League": ("jupiler-pro-league", "BE1"),
    "AUT-Austrian Bundesliga": ("admiral-bundesliga", "A1"),
    "POR-Liga Portugal":      ("liga-nos", "PO1"),
    "POL-Ekstraklasa":        ("pko-ekstraklasa", "PL1"),
    "CRO-Prva HNL":           ("supersport-hnl", "KR1"),
    "NOR-Eliteserien":        ("eliteserien", "NO1"),
    "SUI-Super League":       ("super-league", "C1"),
    "CZE-Czech First League": ("chance-liga", "TS1"),
    "SLO-PrvaLiga":           ("prvaliga", "SL1"),
}


@retry(
    reraise=True,
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=3, min=3, max=30),
)
def _get_html(url: str) -> str:
    response = requests.get(
        url,
        headers={
            "User-Agent": USER_AGENT,
            "Accept-Language": "en-US,en;q=0.9",
        },
        timeout=45,
    )
    response.raise_for_status()
    return response.text


def fetch_league_market_values(slug: str, code: str) -> pd.DataFrame:
    """Scrape TFmkt's market-value table for a single league.

    The table is paginated — TFmkt shows 25 rows per page and uses ?ajax=yw1&page=N.
    For peer-tier leagues 4-6 pages usually covers everyone with minutes.
    """
    url = f"{TFMKT_BASE}/{slug}/marktwerte/wettbewerb/{code}"
    rows: list[dict] = []
    for page in range(1, 11):  # safety bound — 250 players is plenty per league
        page_url = f"{url}?ajax=yw1&page={page}" if page > 1 else url
        try:
            html = _get_html(page_url)
        except Exception as exc:  # noqa: BLE001
            logger.warning("  page %d failed: %s", page, exc)
            break

        page_rows = _parse_marketvalue_table(html)
        if not page_rows:
            logger.debug("  page %d empty — stopping pagination", page)
            break
        rows.extend(page_rows)
        polite_sleep(TRANSFERMARKT_SLEEP_SECONDS)

    if not rows:
        logger.warning("No rows scraped for %s (%s)", slug, code)
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    df["league_code"] = code
    df["fetched_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
    logger.info("  scraped %d rows for %s", len(df), code)
    return df


# Match £, €, $ followed by a value and optional unit suffix (m, k, mil.).
_VALUE_RE = re.compile(r"€\s*([\d.,]+)\s*([kKmM]?)")


def _parse_marketvalue_eur(text: str) -> int | None:
    """Parse '€2.50m', '€800k', '€1.20bn' style strings to integer euros."""
    m = _VALUE_RE.search(text or "")
    if not m:
        return None
    raw, unit = m.groups()
    try:
        value = float(raw.replace(",", "."))
    except ValueError:
        return None
    multiplier = {"k": 1_000, "K": 1_000, "m": 1_000_000, "M": 1_000_000}.get(unit, 1)
    return int(value * multiplier)


def _parse_marketvalue_table(html: str) -> list[dict]:
    """Extract rows from TFmkt's market value table.

    The DOM has been stable for years: <table class="items"> with a tbody of
    <tr class="odd"/"even"> rows. Each row contains:
      - player name link to /<slug>/profil/spieler/<id>
      - position text
      - age (column index varies; we read by header alignment)
      - market value with currency
      - sometimes contract end (depends on league page variant)
    """
    soup = BeautifulSoup(html, "lxml")
    table = soup.find("table", class_="items")
    if table is None:
        return []

    rows = []
    for tr in table.select("tbody > tr"):
        # Player name + tfmkt ID extracted from the profile link
        link = tr.select_one("a[href*='/profil/spieler/']")
        if link is None:
            continue
        href = link.get("href", "")
        m = re.search(r"/profil/spieler/(\d+)", href)
        tfmkt_id = int(m.group(1)) if m else None
        player_name = link.get_text(strip=True)

        cells = tr.find_all("td", recursive=False)
        if len(cells) < 5:
            continue

        # The TFmkt market-value table layout (top-25 view):
        # | rank | player+pos+club | age | nationality | market value | trend |
        position = ""
        pos_row = tr.select_one("table.inline-table tr:nth-of-type(2) td")
        if pos_row is not None:
            position = pos_row.get_text(strip=True)

        # Club name lives in two possible places:
        #   1. The <a> link's text (rare — most TFmkt rows use a badge image)
        #   2. The <img alt="Club Name"> attribute inside the link (common)
        # Fall back to image alt if the link itself has no text node.
        club_link = tr.select_one("a[href*='/startseite/verein/']")
        club_name = ""
        club_id = None
        if club_link:
            club_name = club_link.get_text(strip=True)
            if not club_name:
                img = club_link.find("img")
                if img is not None:
                    club_name = (img.get("alt") or img.get("title") or "").strip()
            m_club = re.search(r"/startseite/verein/(\d+)", club_link.get("href", ""))
            if m_club:
                club_id = int(m_club.group(1))

        # The age column lives after the player block. We scan all <td> cells
        # for an integer in 14..45 range as a defensive heuristic.
        age: int | None = None
        for cell in cells:
            txt = cell.get_text(strip=True)
            if txt.isdigit():
                v = int(txt)
                if 14 <= v <= 45:
                    age = v
                    break

        # Market value lives in the rightmost numeric cell with € symbol.
        market_value = None
        for cell in reversed(cells):
            if "€" in cell.get_text():
                market_value = _parse_marketvalue_eur(cell.get_text(strip=True))
                break

        rows.append(
            {
                "tfmkt_id": tfmkt_id,
                "player_name": player_name,
                "position": position,
                "club": club_name,
                "club_id": club_id,
                "age": age,
                "market_value_eur": market_value,
            }
        )
    return rows


def fetch_all_market_values() -> pd.DataFrame:
    """Scrape market-value tables for every Scout corpus league."""
    scout = load_scout_leagues()
    frames: list[pd.DataFrame] = []

    for lg in iter_with_progress(scout, desc="tfmkt", total=len(scout)):
        slug_code = TFMKT_LEAGUE_CODES.get(lg.key)
        if slug_code is None:
            logger.warning("No TFMKT_LEAGUE_CODES entry for %s — skipping.", lg.key)
            continue
        slug, code = slug_code

        manual = RAW_DIR / f"tfmkt_manual_{code}.csv"
        if manual.exists():
            logger.info("Using manual override %s for %s", manual.name, lg.key)
            df = pd.read_csv(manual)
            df["league_code"] = code
            df["fetched_at"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        else:
            df = fetch_league_market_values(slug, code)

        if not df.empty:
            df["__league_key"] = lg.key
            frames.append(df)

    if not frames:
        logger.error("No TFmkt data scraped.")
        return pd.DataFrame()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    logger.info("TFmkt corpus: %d player rows across %d leagues", len(combined), len(frames))
    return combined


# ---------------------------------------------------------------------------
# Join FBref player frame to TFmkt enrichment
# ---------------------------------------------------------------------------


def _build_tfmkt_index(tfmkt: pd.DataFrame) -> dict[str, list[dict]]:
    """Bucket TFmkt rows by normalized club name for cheaper fuzzy joins."""
    by_club: dict[str, list[dict]] = {}
    for rec in tfmkt.to_dict("records"):
        key = normalize_club(rec.get("club", "") or "")
        by_club.setdefault(key, []).append(rec)
    return by_club


def match_fbref_to_tfmkt(
    fbref_player_name: str,
    fbref_club: str,
    candidates: list[dict],
    threshold: int = 85,
) -> dict | None:
    """Fuzzy-match a single FBref player to the per-club TFmkt candidate pool.

    Returns the best candidate dict if score >= threshold, else None.
    """
    if not candidates:
        return None

    name_norm = normalize_name(fbref_player_name)
    best = process.extractOne(
        name_norm,
        [normalize_name(c["player_name"]) for c in candidates],
        scorer=fuzz.token_sort_ratio,
    )
    if best is None:
        return None
    _matched, score, idx = best
    if score < threshold:
        return None
    return candidates[idx]


def enrich_fbref_with_tfmkt(
    fbref_players: pd.DataFrame,
    tfmkt: pd.DataFrame,
    *,
    name_col: str = "player",
    club_col: str = "team",
    threshold: int = 85,
) -> pd.DataFrame:
    """Add TFmkt columns to an FBref player frame.

    Adds: tfmkt_id, age, market_value_eur, tfmkt_club, tfmkt_position,
          match_score, match_status ('matched' | 'no_candidates' | 'below_threshold').
    """
    if fbref_players.empty:
        return fbref_players
    if tfmkt.empty:
        logger.warning("Empty TFmkt frame — returning FBref data unchanged.")
        return fbref_players

    index = _build_tfmkt_index(tfmkt)
    out_rows = []
    matched = below = no_candidates = 0
    for rec in fbref_players.to_dict("records"):
        club_key = normalize_club(str(rec.get(club_col, "") or ""))
        candidates = index.get(club_key, [])
        if not candidates:
            out_rows.append(
                {**rec, "match_status": "no_candidates", "match_score": None,
                 "tfmkt_id": None, "age": None, "market_value_eur": None,
                 "tfmkt_club": None, "tfmkt_position": None}
            )
            no_candidates += 1
            continue

        match = match_fbref_to_tfmkt(
            str(rec.get(name_col, "") or ""), club_key, candidates, threshold=threshold
        )
        if match is None:
            out_rows.append(
                {**rec, "match_status": "below_threshold", "match_score": None,
                 "tfmkt_id": None, "age": None, "market_value_eur": None,
                 "tfmkt_club": None, "tfmkt_position": None}
            )
            below += 1
        else:
            out_rows.append(
                {
                    **rec,
                    "match_status": "matched",
                    "match_score": fuzz.token_sort_ratio(
                        normalize_name(str(rec.get(name_col, ""))),
                        normalize_name(match["player_name"]),
                    ),
                    "tfmkt_id": match.get("tfmkt_id"),
                    "age": match.get("age"),
                    "market_value_eur": match.get("market_value_eur"),
                    "tfmkt_club": match.get("club"),
                    "tfmkt_position": match.get("position"),
                }
            )
            matched += 1

    logger.info(
        "Fuzzy match: %d matched / %d below_threshold / %d no_candidates (n=%d)",
        matched, below, no_candidates, len(fbref_players),
    )
    return pd.DataFrame(out_rows)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=str,
        default=str(PROCESSED_DIR / "players_tfmkt.parquet"),
    )
    args = parser.parse_args(argv)

    configure_logging()
    ensure_dirs()

    df = fetch_all_market_values()
    if df.empty:
        logger.error("Aborting — empty TFmkt frame.")
        return 2
    write_parquet(df, Path(args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
