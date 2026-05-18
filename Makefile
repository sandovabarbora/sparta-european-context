# Sparta European Context — Phase pipeline targets.
#
# All targets assume the project's virtualenv has been provisioned via `uv sync`.
# Heavy network targets honour soccerdata's on-disk cache at ~/soccerdata/ — do
# NOT `make clean` mid-development unless you want to re-pay the FBref crawl tax.

PY := uv run python
PYTEST := uv run pytest

.PHONY: help install install-fallback install-dev install-pdf \
        leagues smoke fetch-teams fetch-players fetch-elo fetch-all \
        atlas scout report all \
        test lint format \
        clean clean-cache clean-all

help:
	@echo "Sparta European Context — make targets"
	@echo ""
	@echo "  install            Sync core dependencies (uv sync)"
	@echo "  install-dev        Sync with dev extras (pytest, ruff, jupyter)"
	@echo ""
	@echo "  leagues            Install custom leagues into ~/soccerdata/config/"
	@echo "  smoke              Canary: one FBref call per (league, stat_type)"
	@echo "  verify-auth        Check FBref Pro cookie unblanks advanced stats"
	@echo ""
	@echo "  fetch-teams        Pull team season stats for Atlas corpus"
	@echo "  fetch-players      Pull player season stats for Scout corpus"
	@echo "  fetch-elo          Pull ClubElo snapshot for Atlas corpus"
	@echo "  fetch-all          fetch-teams + fetch-players + fetch-elo"
	@echo ""
	@echo "  atlas              Features + reduce + cluster (Phase 2)"
	@echo "  scout              Filter + similarity (Phase 3)"
	@echo "  report             Render outputs/index.html (Phase 4)"
	@echo "  all                fetch-all + atlas + scout + report"
	@echo ""
	@echo "  test               Run unit tests (offline only)"
	@echo "  lint               ruff check"
	@echo "  format             ruff format"
	@echo "  clean              Remove processed outputs (keeps caches)"
	@echo "  clean-cache        Remove soccerdata cache (DANGEROUS — re-scrapes)"

install:
	uv sync

install-dev:
	uv sync --extra dev

install-pdf:
	uv sync --extra pdf

leagues:
	$(PY) -m sparta_european_context.leagues_setup

smoke: leagues
	$(PY) -m sparta_european_context.smoke

verify-auth:
	$(PY) -m sparta_european_context.verify_auth

fetch-teams:
	$(PY) -m sparta_european_context.fetch_teams

fetch-players:
	$(PY) -m sparta_european_context.fetch_players

fetch-elo:
	$(PY) -m sparta_european_context.fetch_elo

fetch-tfmkt:
	$(PY) -m sparta_european_context.fetch_transfermarkt

fetch-understat:
	$(PY) -m sparta_european_context.fetch_understat

fetch-all: fetch-elo fetch-teams fetch-players fetch-tfmkt fetch-understat

inspect:
	$(PY) -m sparta_european_context.inspect_phase1

atlas:
	$(PY) -m sparta_european_context.atlas

atlas-features:
	$(PY) -m sparta_european_context.atlas_features

atlas-reduce:
	$(PY) -m sparta_european_context.atlas_reduce

atlas-cluster:
	$(PY) -m sparta_european_context.atlas_cluster

atlas-trajectory:
	$(PY) -m sparta_european_context.atlas_trajectory

outcome-analysis:
	$(PY) -m sparta_european_context.outcome_analysis

predictor:
	$(PY) -m sparta_european_context.cl_predictor

predictor-rigorous:
	$(PY) -m sparta_european_context.cl_predictor_rigorous

scout:
	$(PY) -m sparta_european_context.scout

scout-corpus:
	$(PY) -m sparta_european_context.scout_corpus

scout-similarity:
	$(PY) -m sparta_european_context.scout_similarity

report:
	$(PY) -m sparta_european_context.render

deploy: report
	@# GitHub Pages serves /docs/index.html on the main branch. Mirror
	@# outputs/ → docs/ so each `make deploy` updates what's live.
	@mkdir -p docs
	cp outputs/index.html docs/index.html
	@echo "Deployed to docs/index.html — commit + push to update GitHub Pages."

all: fetch-all atlas scout report

test:
	$(PYTEST) -m "not network"

lint:
	uv run ruff check .

format:
	uv run ruff format .

clean:
	rm -rf data/processed/*.parquet outputs/*.html outputs/*.pdf outputs/figures/*

clean-cache:
	@echo "Removing ~/soccerdata/ cache — next scrape will be slow."
	rm -rf ~/soccerdata/
	rm -rf data/cache/*

clean-all: clean clean-cache
	rm -rf .pytest_cache .ruff_cache
	rm -rf src/*.egg-info
