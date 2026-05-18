"""Offline tests for config files and pure-Python helpers.

No network. No FBref. Safe to run on every commit / in CI.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

from sparta_european_context.config import CONFIG_DIR
from sparta_european_context.fetch_teams import CorpusClub, load_corpus
from sparta_european_context.fetch_players import load_scout_leagues
from sparta_european_context.fetch_transfermarkt import TFMKT_LEAGUE_CODES
from sparta_european_context.leagues_setup import load_our_leagues
from sparta_european_context.utils import normalize_club, normalize_name


# ---------------------------------------------------------------------------
# Files exist
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("filename", [
    "leagues.json",
    "corpus_clubs.yaml",
    "scout_leagues.yaml",
    "scout_profiles.yaml",
])
def test_config_files_exist(filename: str) -> None:
    assert (CONFIG_DIR / filename).exists(), f"{filename} missing under {CONFIG_DIR}"


# ---------------------------------------------------------------------------
# leagues.json schema
# ---------------------------------------------------------------------------


def test_leagues_json_parses_and_validates() -> None:
    entries = load_our_leagues()
    assert entries, "leagues.json yielded zero entries"
    for name, conf in entries.items():
        assert "FBref" in conf, f"{name} missing 'FBref' key"
        assert isinstance(conf["FBref"], str)
        assert conf["season_code"] in {"single-year", "multi-year"}, (
            f"{name} has invalid season_code (soccerdata enum: single-year | multi-year)"
        )


def test_leagues_json_no_trailing_whitespace_in_values() -> None:
    raw = (CONFIG_DIR / "leagues.json").read_text(encoding="utf-8")
    data = json.loads(raw)
    for name, conf in data.items():
        if name.startswith("_"):
            continue
        for k, v in conf.items():
            if isinstance(v, str):
                assert v == v.strip(), f"{name}.{k} has surrounding whitespace"


# ---------------------------------------------------------------------------
# Corpus
# ---------------------------------------------------------------------------


def test_corpus_loads_and_has_target_size() -> None:
    clubs = load_corpus()
    # Per brief §4.2: target ~40-45 clubs, capped at 45.
    assert 35 <= len(clubs) <= 50, f"unexpected corpus size: {len(clubs)}"


def test_corpus_has_sparta_praha() -> None:
    """The whole report hinges on Sparta being present and in the CL cohort."""
    clubs = load_corpus()
    sparta = next((c for c in clubs if c.display_name == "Sparta Praha"), None)
    assert sparta is not None, "Sparta Praha missing from corpus"
    assert sparta.cohort == "cl_league_phase"
    assert sparta.league == "CZE-Czech First League"


def test_corpus_clubs_unique_by_display_name() -> None:
    clubs = load_corpus()
    names = [c.display_name for c in clubs]
    assert len(names) == len(set(names)), "duplicate display_name in corpus"


def test_corpus_cohorts_cover_all_categories() -> None:
    clubs = load_corpus()
    cohorts = {c.cohort for c in clubs}
    assert {"cl_league_phase", "el_top", "peer_tier", "czech_reference"} <= cohorts


def test_corpus_czech_reference_excludes_sparta() -> None:
    """Sparta is in CL cohort, NOT czech_reference (which is for comparison)."""
    clubs = load_corpus()
    czech_ref = [c for c in clubs if c.cohort == "czech_reference"]
    assert "Sparta Praha" not in {c.display_name for c in czech_ref}


# ---------------------------------------------------------------------------
# Scout leagues
# ---------------------------------------------------------------------------


def test_scout_leagues_loads() -> None:
    leagues = load_scout_leagues()
    assert len(leagues) >= 8, f"too few scout leagues: {len(leagues)}"


def test_scout_leagues_have_tfmkt_codes() -> None:
    """Every Scout corpus league must have a Transfermarkt URL code mapped."""
    leagues = load_scout_leagues()
    missing = [lg.key for lg in leagues if lg.key not in TFMKT_LEAGUE_CODES]
    assert not missing, f"TFmkt codes missing for: {missing}"


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inp,expected", [
    ("Sparta Praha", "sparta praha"),
    ("Atlético Madrid", "atletico madrid"),
    ("Bayer 04 Leverkusen", "bayer 04 leverkusen"),
    ("Crvena zvezda", "crvena zvezda"),
    ("", ""),
])
def test_normalize_name(inp: str, expected: str) -> None:
    assert normalize_name(inp) == expected


@pytest.mark.parametrize("inp,expected", [
    ("Liverpool FC", "liverpool"),
    ("Bayer 04 Leverkusen", "bayer 04 leverkusen"),
    ("Manchester United FC", "manchester united"),
    ("Real Madrid CF", "real madrid"),
])
def test_normalize_club_strips_suffix(inp: str, expected: str) -> None:
    assert normalize_club(inp) == expected


def test_corpus_club_dataclass_roundtrip() -> None:
    """CorpusClub is frozen — required for being usable in sets/dict keys."""
    c = CorpusClub(
        display_name="Test", fbref_name="Test", clubelo_name="Test",
        league="X", cohort="peer_tier", country="XYZ",
    )
    with pytest.raises((AttributeError, Exception)):
        c.display_name = "Other"  # type: ignore[misc]
