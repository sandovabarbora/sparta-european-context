"""Offline tests for the Transfermarkt HTML parser.

We don't hit TFmkt — we use a tiny fixture with the relevant DOM shape.
"""

from __future__ import annotations

import pandas as pd

from sparta_european_context.fetch_transfermarkt import (
    _parse_marketvalue_eur,
    _parse_marketvalue_table,
    enrich_fbref_with_tfmkt,
)


def test_parse_marketvalue_eur_variants() -> None:
    assert _parse_marketvalue_eur("€2.50m") == 2_500_000
    assert _parse_marketvalue_eur("€800k") == 800_000
    assert _parse_marketvalue_eur("€1.20m") == 1_200_000
    assert _parse_marketvalue_eur("€500") == 500
    assert _parse_marketvalue_eur("") is None
    assert _parse_marketvalue_eur("not money") is None


def test_parse_marketvalue_table_basic() -> None:
    """Minimal HTML representative of TFmkt's marktwerte table."""
    html = """
    <table class="items">
      <tbody>
        <tr class="odd">
          <td class="zentriert">1</td>
          <td>
            <table class="inline-table">
              <tr>
                <td>
                  <a href="/jan-novak/profil/spieler/123456">Jan Novák</a>
                </td>
              </tr>
              <tr><td>Midfield</td></tr>
            </table>
          </td>
          <td>22</td>
          <td>
            <a href="/sparta-praha/startseite/verein/197">
              <img alt="Sparta Praha" />
            </a>
            Sparta Praha
          </td>
          <td class="rechts hauptlink">€2.50m</td>
        </tr>
      </tbody>
    </table>
    """
    rows = _parse_marketvalue_table(html)
    assert len(rows) == 1
    row = rows[0]
    assert row["tfmkt_id"] == 123456
    assert row["player_name"] == "Jan Novák"
    assert row["age"] == 22
    assert row["club_id"] == 197
    assert row["market_value_eur"] == 2_500_000


def test_enrich_fbref_with_tfmkt_matches_by_name_and_club() -> None:
    """Smoke check the fuzzy join path."""
    fbref = pd.DataFrame([
        {"player": "Jan Novak", "team": "Sparta Praha"},
        {"player": "Made Up Name", "team": "Sparta Praha"},  # below threshold
        {"player": "Unknown Person", "team": "Atlantis FC"},  # no candidates
    ])
    tfmkt = pd.DataFrame([
        {"player_name": "Jan Novák", "club": "Sparta Praha", "tfmkt_id": 1,
         "age": 22, "market_value_eur": 2_500_000, "position": "MF"},
        {"player_name": "Petr Other", "club": "Sparta Praha", "tfmkt_id": 2,
         "age": 28, "market_value_eur": 800_000, "position": "DF"},
    ])
    out = enrich_fbref_with_tfmkt(fbref, tfmkt, threshold=85)
    assert set(out["match_status"]) >= {"matched", "below_threshold", "no_candidates"}
    matched = out[out["match_status"] == "matched"]
    assert len(matched) == 1
    assert matched.iloc[0]["tfmkt_id"] == 1
    assert matched.iloc[0]["age"] == 22
