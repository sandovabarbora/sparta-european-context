# Project status — end of session 2026-05-18 (II)

## Major pivot: brief's 8-metric vector is not publicly accessible

**The fundamental finding:** FBref permanently blanks the per-team aggregated
advanced-metric tables (passing, defense, possession, advanced shooting
including xG) for ALL public viewers — including FBref Pro / Stathead trial
subscribers. Verified end-to-end:

1. ✓ FBref Pro trial active (`stathead_sites: "all"`, `stathead_type: trial`
   in the JWT claims)
2. ✓ Selenium cookie injection works: HTML contains `class="user logged_in"`
   and `Welcome Barbora` rendered server-side
3. ✗ Squad-aggregate cells on `/passing/`, `/defense/`, `/possession/`
   pages are uniformly `class="iz"` (incomplete-zero, blanked)
4. ✓ User's own logged-in-browser screenshot of the same page shows
   identical blanks — proves it's not a scraping artifact
5. ✗ Older seasons (2022-23, 2023-24) also blanked → not season-specific
6. ✗ Per-match `read_team_match_stats(stat_type='shooting')` returns
   populated basic stats but still no xG
7. ✓ Understat covers Big-5 leagues only with full per-match xG + PPDA +
   deep_completions (verified Arsenal 24-25: xG/90 = 1.94, xGA/90 = 1.05)
8. ✗ Understat does NOT cover Champions League, Czech League, or any
   other smaller European league

**Bottom line:** xG-grade metrics exist publicly only for Big-5 league clubs.
Sparta Praha (Czech First League) has no public xG source. Brief's
methodology cannot be executed as originally written.

## Pivot chosen: hybrid vector with imputation (option C)

**Big-5 league clubs (22 of 36 CL clubs in our corpus):**
- xG, xGA, PPDA, deep_completions, expected_points — full Understat data
- Possession, basic shooting, fouls/cards — FBref free

**Non-Big-5 clubs (23 including Sparta, Slavia, Plzeň, Sturm Graz,
Salzburg, Dinamo Zagreb, Shakhtar, Slovan Bratislava, Red Star Belgrade,
PSV, Feyenoord, Sporting CP, Benfica, Celtic, Club Brugge, Young Boys,
PAOK, Ferencváros, Tottenham[EL], Lyon[EL], Lazio[EL], Eintracht
Frankfurt[EL], Athletic Club[EL]):**
- Possession, basic shooting, fouls/cards — FBref free (uniform)
- xG, PPDA, deep_completions — **imputed** in Phase 2 from a regression
  trained on Big-5 Understat data: `xg ≈ f(shots, SoT, possession,
  goals)`. PPDA imputed similarly from foul/recovery patterns.

**Disclosure requirement:** the report's Limitations section MUST state
that for ~half the corpus the xG values are model-imputed, not measured.
Sparta's position in the Atlas is therefore *directionally indicative,
not definitive*. This is consistent with the brief's overall stance
discipline (everything about Sparta is a hypothesis requiring internal
validation).

## What's on disk after this session

| Output | Status | Rows |
|---|---|---|
| `config/leagues.json` | committed | 19 custom leagues |
| `~/soccerdata/config/league_dict.json` | merged | 19 custom + defaults |
| `data/processed/team_stats_understat.parquet` | ✓ fetched | 96 (Big-5 × 2024-25) |
| `data/processed/elo_snapshot.parquet` | running | ~45 expected |
| `data/processed/team_stats_raw.parquet` | running | ~17 leagues × 5 stat types |
| `data/processed/players_fbref.parquet` | not yet run | — |
| `data/processed/players_tfmkt.parquet` | not yet run | — |

## Phase 2 imputation plan (next session — first deliverable)

Build `src/sparta_european_context/atlas_features.py` with:

```python
def build_imputed_vector(fbref_row, understat_row=None, model=None) -> np.ndarray:
    """Return 8-dim style vector. If understat_row missing, impute via model."""
    if understat_row is not None:
        # Big-5 club: direct measured xG/PPDA + uniform FBref basic stats
        return concat_measured_vector(fbref_row, understat_row)
    # Non-Big-5 club: impute the 3 missing dims from FBref basics
    return concat_imputed_vector(fbref_row, model)


def train_imputer(big5_paired_df):
    """Train xG, PPDA, deep_comp ~ f(shots, SoT, possession, goals, cards)."""
    from sklearn.linear_model import RidgeCV  # one model per imputed metric
    ...
```

Validation plan:
- 5-fold CV on the Big-5 set (mask-then-predict): R² target ≥ 0.70 for
  xG, ≥ 0.50 for PPDA, ≥ 0.60 for deep_completions. If lower than that,
  flag in the report.
- Sparta's imputed xG should be cross-checked against any public
  estimate (e.g. WhoScored rating, Sofascore xG if available) — and any
  large discrepancy is itself a methodology note worth disclosing.

## File index for next session

Most useful files to read first:
- `STATUS.md` (this file) — resume instructions + pivot rationale
- `README.md` — public-facing overview + known data gaps + limitations
- `src/sparta_european_context/fetch_understat.py` — Big-5 xG source
- `src/sparta_european_context/fetch_teams.py` — FBref basic-stats path
- `src/sparta_european_context/auth.py` — cookie injection (still useful
  to be logged in for some pages, even if not for xG)
- `data/processed/*.parquet` — what's on disk
- `config/corpus_clubs.yaml` — 45-club corpus with cohort tags

## What auth.py still does for us

Even though Stathead trial doesn't unblock xG, the cookie injection is
**still worth keeping wired** because:
1. Logged-in browsing avoids some rate-limit thresholds
2. Future paid tier (full Pro, not trial) might unblock more — and the
   code path is ready
3. Stathead.com query tool (separate URL surface) IS unlocked and could
   be a future data source for CSV exports

## Resume instructions (next session, first 5 minutes)

```bash
cd /Users/barbora.sandova/Documents/Coding/sandbox/sparta-european-context

# 1. Restore env
uv sync --extra dev

# 2. Confirm tests still pass
make test

# 3. Inspect what's already fetched
make inspect

# 4. Begin Phase 2 — build atlas_features.py with imputation model
#    (see Phase 2 plan above)
```

## Phase 1 acceptance criteria — status

Per brief §11:

- [x] Tests pass — 42/42 offline
- [x] No tactical recommendations in any code/doc
- [x] No tone of audit/criticism — stance discipline maintained
- [x] Repo structure matches brief §7
- [x] Understat data fetched (Big-5 coverage)
- [x] ClubElo snapshot fetched (or in progress)
- [x] Atlas corpus team-stats fetched (or in progress)
- [ ] Player corpus (Scout) — not yet run; less critical than Atlas
- [ ] Transfermarkt enrichment — not yet run
- [ ] Atlas / Scout / report — Phase 2-4 work, blocked on imputation
      model design
