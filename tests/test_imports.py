"""Sanity check: every module imports without optional dependencies blowing up.

If `soccerdata` or `umap-learn` are not installed, this catches it early.
"""

from __future__ import annotations

import importlib

import pytest

MODULES = [
    "sparta_european_context",
    "sparta_european_context.config",
    "sparta_european_context.utils",
    "sparta_european_context.auth",
    "sparta_european_context.leagues_setup",
    "sparta_european_context.smoke",
    "sparta_european_context.fetch_teams",
    "sparta_european_context.fetch_players",
    "sparta_european_context.fetch_elo",
    "sparta_european_context.fetch_transfermarkt",
    "sparta_european_context.fetch_understat",
    "sparta_european_context.fbref_direct",
    "sparta_european_context.atlas_features",
    "sparta_european_context.atlas_reduce",
    "sparta_european_context.atlas_cluster",
    "sparta_european_context.atlas_trajectory",
    "sparta_european_context.atlas",
    "sparta_european_context.scout_corpus",
    "sparta_european_context.scout_similarity",
    "sparta_european_context.scout",
    "sparta_european_context.outcome_analysis",
    "sparta_european_context.cl_predictor",
    "sparta_european_context.cl_predictor_rigorous",
    "sparta_european_context.render",
    "sparta_european_context.inspect_phase1",
    "sparta_european_context.verify_auth",
]


@pytest.mark.parametrize("modname", MODULES)
def test_import(modname: str) -> None:
    importlib.import_module(modname)
