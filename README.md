# Sparta European Context

Methodological positioning of **Sparta Praha** within the European club style space, built on public data. Two analytical layers:

1. **European Style Atlas** — a 2D map of ~40–45 European clubs (UEFA Champions League 2024/25 League Phase, Europa League top finishers, peer-tier non-CL clubs, Czech domestic reference) projected from eight stylistic metrics. Sparta is identified as *one club within a cohort*, with its nearest neighbours, cluster membership, and trajectory under the current head-coach cycle reported alongside.

2. **Scout Cone** — a profile-driven similarity search across peer-tier European leagues (Eredivisie, Belgian Pro League, Austrian Bundesliga, Liga Portugal, Ekstraklasa, HNL, Eliteserien, Super League, Czech First League, PrvaLiga), filtered by age, market value, and minutes, ranked by cosine similarity to hand-curated profile vectors.

## Framing

This repository is a **methodological showcase on public data**, not strategic advice. Every claim about Sparta is grounded in either (a) a peer-cohort comparison, or (b) an explicit note that internal-data validation is required. The output is intended to demonstrate a replicable analytical method that could be applied with substantially more signal to internal data sources (event data, tracking, training load) which the public does not have access to.

No tactical recommendations are produced.

## Data sources

| Source | Use | License |
|---|---|---|
| [FBref](https://fbref.com/) via [`soccerdata`](https://soccerdata.readthedocs.io/) | Team + player season stats | FBref ToS — academic / non-commercial |
| [Transfermarkt](https://www.transfermarkt.com/) | Player age, market value, contract | TFmkt ToS — scraped politely with rate limits |
| [ClubElo](http://clubelo.com/) | Orthogonal team-strength sanity check | CC-BY-NC-SA |

## Pipeline

```
Phase 1  — data ingestion        →  data/processed/*.parquet
Phase 2  — Atlas: features →     →  PCA / UMAP / KMeans / neighbours
Phase 3  — Scout: corpus + sim   →  ranked candidates per profile
Phase 4  — render                →  outputs/index.html  (Czech)
```

## Quick start

```bash
# 1. Install dependencies (uv recommended)
make install-dev

# 2. Install custom league configs into ~/soccerdata/
make leagues

# 3. Canary smoke test — one FBref call per league
make smoke

# 4. Fetch the data (slow; respects FBref rate limits)
make fetch-all

# 5. Subsequent phases (placeholder — implemented in Phase 2+)
make atlas
make scout
make report
```

See `make help` for all targets.

## Project structure

```
config/           leagues.json, corpus_clubs.yaml, scout_leagues.yaml, scout_profiles.yaml
src/sparta_european_context/
  config.py       paths, logging, seeds, scraping cadence
  leagues_setup.py
  smoke.py        canary scrape test
  fetch_teams.py
  fetch_players.py
  fetch_elo.py
  fetch_transfermarkt.py
  utils.py        normalization + IO helpers
templates/        Jinja2 report templates (Phase 4)
notebooks/        sanity-check notebooks
tests/            offline tests for configs, parsers, IO
data/             raw/ (gitignored), processed/, cache/
outputs/          generated index.html
```

## Data architecture (hybrid sources)

This project uses **two complementary data sources**, because no single public source covers all 45 corpus clubs with the full advanced-metric vector the methodology needs:

| Cohort | Source | Metrics available |
|---|---|---|
| Big-5 league clubs (~22 of 36 CL clubs) | Understat | xG, xGA, PPDA, deep completions, expected points — all per-match aggregated to season |
| All 45 corpus clubs | FBref free (via `soccerdata`) | possession %, shots, SoT, fouls/cards, basic per-90s |
| Non-Big-5 clubs (Sparta, Slavia, peer-tier) | Imputed in Phase 2 | xG, PPDA, deep completions imputed from a regression model trained on Big-5 data |

This hybrid approach is necessary because FBref restricts per-team advanced-metric tables (passing, defense, possession, advanced shooting including xG) to enterprise data-API customers — verified 2026-05-18 against both free-tier and Stathead Pro trial access. Understat covers Big-5 leagues but no European cup competitions and no smaller domestic leagues; Sparta Praha (Czech First League) is therefore handled via imputation.

The Atlas report's Limitations section discloses this explicitly: positions for Sparta and other non-Big-5 clubs are *directionally indicative, not measured*, and warrant internal-data validation.

## Known data gaps

As of 2026-05-18, the live FBref smoke (`make smoke`) reports the following per-league scraping status against soccerdata 1.9.0:

| League | Status | Mitigation |
|---|---|---|
| Big-5 (ENG, ESP, FRA, GER, ITA) | OK | — |
| CZE Czech First League | OK | — |
| NED Eredivisie | OK | — |
| BEL Belgian Pro League | OK | — |
| POR Liga Portugal | OK | — |
| POL Ekstraklasa | OK | — |
| NOR Eliteserien | OK | — |
| SUI Super League | OK | — |
| GRE / HUN / SCO / SRB / UKR | OK | — |
| INT Champions League | OK (default) | — |
| INT Europa League | OK (default) | — |
| **AUT Austrian Bundesliga** | FAIL — no parseable tables | Sturm Graz, Salzburg → CL data only (8 matches) |
| **CRO Prva HNL** | FAIL — no parseable tables | Dinamo Zagreb → CL data only (8 matches) |
| **SVK Super Liga** | FAIL — no parseable tables | Slovan Bratislava → CL data only (8 matches) |
| **SLO PrvaLiga** | FAIL — no parseable tables | Drops ~30 Scout candidates; no Atlas impact |

The four `FAIL` rows reflect a soccerdata-side parsing limitation, not a config bug — FBref serves those competitions but the `Squad Standard Stats` table apparently uses a non-standard DOM identifier. Phase 2 (`atlas_features.py`) will detect missing-domestic clubs and fall back to their CL/EL aggregate row.

## Limitations

The full limitations section appears in the Czech-language rendered report (`outputs/index.html`). In summary: this analysis works with public data only; it cannot see tracking, event-level, or training-load data that an internal football operation would use. Statistical style fingerprints do not capture tactical intent, seasonal context, or opponent effect. Sample sizes for European competition (8 matches per club in the CL League Phase) are adequate for stylistic aggregation but not for performance judgement. Every Scout candidate requires internal verification before being treated as a real recruitment target.

## License

MIT — see [LICENSE](./LICENSE). The methodology and code may be cloned, audited, and adapted freely.

## Author

Barbora Šandová — Data & Cloud Engineer, Alma Career
[datasimply.eu](https://datasimply.eu)
