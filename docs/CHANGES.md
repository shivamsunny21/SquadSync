# Change log — Deep Learning & GNN extension

## Existing files modified (3)
| File | Why |
|---|---|
| `README.md` | Added the extension overview, results summary, run commands, updated structure and roadmap. All original sections kept. |
| `requirements.txt` | Re-encoded from UTF-16 (PowerShell `pip freeze >`) to UTF-8 so git can diff it. **All original pins unchanged**; added `torch==2.14.1`, `streamlit==1.67.0`, `plotly==7.2.0`, `pytest==9.2.0`. |
| `.gitignore` | Added `.pytest_cache/` and `.streamlit/secrets.toml`. |

No existing Python module or CSV was modified. The new code reuses, unchanged:
`passing_network.get_pass_connections / get_player_positions / calculate_network_metrics / short_name`,
`match_analysis.get_team_summary`, `build_player_features.aggregate_players / add_per90_features`,
`player_similarity.FEATURES / prepare_features / build_similarity_matrix / find_similar_players`,
and `data/processed/player_multi_match.csv`, `player_features.csv`.

## New files
```
.streamlit/config.toml                      dark theme
app/streamlit_app.py, data_access.py, ui.py
app/views/{overview,compatibility,chemistry,xg,formation}.py
src/config.py
src/__init__.py, src/*/__init__.py          package markers (scripts still run as before)
src/data/statsbomb_open.py, event_tables.py, build_event_tables.py, validation.py
src/features/shot_features.py, interaction_features.py
src/analytics/team_chemistry.py
src/models/gnn/{graph_data,gcn,baselines,train_compatibility,inference}.py
src/models/compatibility/{data,score,rgcn,train_role_compat,bootstrap}.py
src/models/xg/{xg_model,train_xg}.py
src/models/formation/engine.py
src/viz/pitch.py
tests/test_core.py
run_pipeline.py
docs/METHODOLOGY.md, docs/CHANGES.md
artifacts/                                  trained models, metrics, predictions (~3 MB)
reports/figures/                            static figures (tracked since 2026-12-06 via a .gitignore exception)
data/processed/ (new tables)                matches, passes, shots, shot_freeze_frames, appearances,
                                            formations, team_match_stats, team_match_summary,
                                            xg_pool_matches, xg_pool_shots, player_match_roles,
                                            pair_match_directed, pair_match_joint, data_manifest.json
```

## Suggested commit (from the project root, Windows PowerShell)
```powershell
git checkout -b feature/deep-learning-extension
git add .
git commit -m "Add GNN compatibility, role-aware R-GCN, team chemistry, neural xG, formation engine and Streamlit dashboard"
```
`data/processed/` stays out of git (existing `.gitignore` rule); regenerate it with `python run_pipeline.py`.

---

# Phase 0 — consolidation and audit corrections (2026-12-06)

The extension (previously only a zip / folder copy) was moved into the original repository on the
branch `feature/deep-learning-extension`. `main` is untouched. An independent audit then corrected
claims that the code and artifacts did not support. **No model was retrained and no shipped metric
was changed**; one evaluation script and one baseline were added.

## Environment
* The project `venv` previously lacked `torch`, `streamlit`, `plotly` and `pytest`, so the
  extension only ran with the system Python. They are now installed into `venv` from the pinned
  `requirements.txt`.

## Code
| File | Change | Why |
|---|---|---|
| `src/models/compatibility/stratified_eval.py` *(new)* | Within-team (per target graph) AUCs with graph-bootstrap CIs, team-indicator AUC, Leverkusen-only / opponent-only AUCs, differences vs pass frequency and vs individual volume → `artifacts/compatibility/stratified_metrics.json` | Pooled AUCs mix Leverkusen and opponent pairs (attack positive rate 49 % vs 29 %); "is a Leverkusen pair" alone scores attack AUC 0.605 |
| `src/models/compatibility/bootstrap.py` | Added `individual_volume_attack/defence` to the methods | This baseline was computed in `metrics.json` but never reported. Existing entries of `bootstrap_ci.json` were verified to be identical after the re-run |
| `run_pipeline.py` | New step 6b runs `stratified_eval` | Keep every reported number reproducible by the pipeline |
| `tests/test_core.py` | New test for the stratified evaluation | Guards the confound check and the volume baseline |
| `.gitignore` | `!reports/figures/*.png` | Evaluation figures are report deliverables; the original `*.png` rule hid them from git |

## Documentation corrections (`docs/METHODOLOGY.md`, `README.md`)
1. **Reproducibility:** "bit-for-bit identical" was false across machines. Re-run on another machine:
   all headline metrics within ±0.007 AUC, conclusions unchanged.
2. **GCN (Module 1a)** renamed to *within-match link completion*: the other pairs' passes from the
   same match are model inputs, so it is not a pre-match forecast. Message passing adds +0.007 AUC.
3. **Compatibility (Module 1b):** new §3.5. Within teams, no method beats individual volume on the
   attacking target; on the defensive target the explainable score, logistic regression, MLP and
   R-GCN all do. Message passing adds nothing over a plain MLP. "Hypothetical" pairs are mostly
   opponent teammates with thin history, so recruitment-style compatibility is not validated.
4. **Formation (Module 4):** matching Leverkusen's real 3-4-2-1 is a sanity check, not validation
   (role fit comes from minutes in that formation); opponent percentiles are measured only against
   Leverkusen.
5. **xG (Module 3):** reproducibility wording corrected; annotator-judged inputs noted. No
   methodological problem found.

---

# Phase 1a — better and more current data (2026-12-06)

Goal: replace the single-team Leverkusen sample with a full league for the event models, and add
current-season Premier League data. Full data card: [`docs/DATA.md`](DATA.md).
**No model was retrained**; the default dataset and every shipped artifact are unchanged.

## New data
| Layer | What | Status |
|---|---|---|
| Event data | StatsBomb Open Data **Premier League 2015/16 — all 380 matches, 20 teams** (368,619 passes, 9,908 shots) | implemented and tested (tables built and validated; models not yet retrained on it) |
| Current results | football-data.co.uk **Premier League 2015/16 → 2026/27**, 4,310 matches, latest 2026-12-03 | implemented and tested (not yet used by a model) |

Validation: all 380 StatsBomb matches join to football-data.co.uk with 0 date and 0 score
mismatches; known final tables (2015/16, 2023/24, 2024/25) are reproduced.

## Code
| File | Change | Why |
|---|---|---|
| `src/config.py` | `SQUADSYNC_DATASET` switch (`leverkusen_2023_24` default, `epl_2015_16`, `arsenal_2003_04`); per-dataset folders; xG pool always excludes the primary competition | Several datasets side by side without overwriting; prevents xG train/test leakage when the primary competition is in the pool |
| `src/data/event_tables.py` | `extract_player_match_stats` | Builds `player_multi_match.csv` from raw JSON for any competition (original script is statsbombpy-based and Leverkusen-only) |
| `src/data/build_event_tables.py` | Writes `player_multi_match.csv` / `player_features.csv` for non-default datasets; manifest records the dataset | Existing similarity / feature code then works unchanged on the new data |
| `src/data/football_data_uk.py` *(new)* | Downloader + tidy tables + validation for football-data.co.uk | Current-season results, form and odds |
| `tests/test_core.py` | 5 new tests (dataset isolation, extractor, loader, completeness) | 22 tests pass |
| `docs/DATA.md` *(new)* | Data card | Sources, terms, coverage, commands, limitations |

## Not done yet (next steps)
* Retrain GCN / R-GCN / compatibility / formation on `epl_2015_16` (the xG pool must be rebuilt
  for that dataset first, because it excludes PL 2015/16).
* Dashboard text is still written for Leverkusen.
* Use the football-data tables for form features and a match-outcome baseline.

---

# Phase 1b — models on the full league, new methods, professional dashboard (2026-12-06)

Everything in "Not done yet" of Phase 1a is now done. Methods and results:
[`docs/METHODOLOGY.md`](METHODOLOGY.md) §4, §5 and §8–§11.

## Status of each piece
| Piece | Status |
|---|---|
| Every model retrained on Premier League 2015/16 (GCN, R-GCN / compatibility, within-team evaluation, xG, synergy) | implemented and tested |
| Replication comparison Leverkusen ↔ Premier League | implemented and tested (two earlier conclusions revised, METHODOLOGY §8.4) |
| Chemistry: centralisation normaliser and same-pairs removal efficiency | implemented and tested (unit tests) |
| Gradient-boosting xG + paired bootstrap comparison | implemented and tested |
| Pair synergy | implemented and tested — **negative result**: not a stable trait, descriptive only |
| Dixon-Coles match model, 2026/27 table and season simulation | implemented and tested; reliably worse than the betting market (expected) |
| Dashboard redesign (9 pages, dataset switch, validated palette) | implemented and tested (headless run of every page and widget on both datasets; browser check) |

## Code
| File | Change | Why |
|---|---|---|
| `src/analytics/team_chemistry.py` | Strength centralisation normalised by (n − 2)·max; removal efficiency averaged over the same pairs before/after | A perfect star scored 90 %, not 100 %; removing a weak player could look like an improvement |
| `src/models/xg/train_xg.py`, `xg_model.py` | HistGradientBoosting (+ isotonic) baseline; `paired_diff_ci`; GBM columns in the shot predictions; optional GBM in the predictor | A strong tabular baseline and a proper paired test, instead of comparing overlapping CIs |
| `src/models/compatibility/synergy.py` *(new)* | Credibility-shrunk pair synergy, rolling evaluation, persistence test | Tests whether pairs combine beyond individual volume |
| `src/models/match_outcome/dixon_coles.py` *(new)* | Dixon-Coles with time decay, ridge, promoted-side offsets, weekly rolling refit, market and base-rate baselines, season Monte Carlo | Current-season output from the only current data the project may use |
| `src/config.py` | `dataset_dirs(name)` | The dashboard can read either dataset's artifacts in one process |
| `src/viz/pitch.py` | Validated palette (fixed categorical order, sequential, diverging, reserved status colours), `style_figure` | One consistent, colour-blind-checked visual system |
| `app/` | Rewritten: navigation with sections, dataset selector (Premier League default), new pages Player profile, Team style comparison, Premier League 2026/27, Replication study; pair-synergy tab; CI verdicts on every model table | Requested: a Premier-League-ready, professional dashboard |
| `.streamlit/config.toml` | New dark theme | Matches the palette |
| `tests/test_core.py` | +3 tests (Dixon-Coles probabilities and gradient, scoring rules and round-robin, synergy shrinkage) | 28 tests pass |
| `.gitignore` | `artifacts/match_outcome/` | Derived from football-data.co.uk ("All Rights Reserved"): local only |

## Artifacts
* New: `artifacts/datasets/epl_2015_16/{compatibility,gnn}/`, `…/xg/xg_gbm.joblib`,
  `artifacts/compatibility/synergy_*`, `season_synergy.csv`, `artifacts/xg/xg_gbm.joblib`.
* Regenerated: both datasets' `xg/` folders (needed for the GBM). The Leverkusen MLP moved from
  external AUC 0.771 to 0.775 (test 0.802 → 0.799). Checked: the same change appears without the GBM
  code, so it is the environment effect already documented, not the GBM (METHODOLOGY §5).
* Local only (git-ignored): `artifacts/match_outcome/`.

## Not done yet
* Arsenal-specific current-season player analysis: no free, licensed current event data exists
  (see DATA.md §7; Impect needs the team's decision, FPL terms not checked).
* The formation engine has no outcome labels and stays an explainable discussion aid.

---

# Dashboard design refresh (2026-12-07)

Presentation only: no model, metric, artifact or data file changed. Every number on the new Home
cards is read from the existing artifacts at run time.

| File | Change | Why |
|---|---|---|
| `.streamlit/config.toml` | Slate dark theme (surfaces `#0e1117` / `#161b22`), Segoe UI Variable fonts, theme-level dataframe, link and sidebar colours, chart palette | A calmer, more professional look; the categorical palette was re-validated (colour-blind and contrast checks) on both new surfaces |
| `app/ui.py` | New CSS design system: hero header with eyebrow and meta chips, carded charts and KPIs, section accent bars, sidebar section labels and status line, footer | Consistent page structure |
| `app/assets/logo.svg`, `logo_mark.svg` *(new)* | Original SquadSync mark (three-node passing network), shown with `st.logo` | Brand in the sidebar |
| `app/streamlit_app.py` | Logo, "Workspace" sidebar block, model-status line, page footer with data attributions | Attributions stay visible on every page |
| `app/views/overview.py` | Home rebuilt: hero, KPI row, eight clickable module cards with one real headline number each | A landing page that explains the product |
| `src/viz/pitch.py` | Chart surfaces and inks match the theme; when a chart has a title and a top legend, they sit on separate rows | Long titles ran under the legend |
| `app/views/*.py` | Marker rings use the surface colour; radar scale labels moved between spokes; xG calibration legend inside the plot; formation minutes shown as whole numbers | Small overlaps and formatting found in the browser check |

Status: implemented and tested (headless run of every page and widget on both datasets, 0 failures;
28 unit tests pass; browser check at 1440 × 900 of every page on the Premier League dataset and of Home, Player
profile and Team style on Leverkusen; automated legend/title overlap check on every chart in every tab).

---

# Frontend v2 — answer-first page template (2026-12-07, branch `feature/frontend-v2`)

Presentation only, plus one wording fix (below). No model, metric, artifact or data file changed. Every
headline, title and number is computed from the existing artifacts and tables at run time; nothing is
hard-coded.

Design rules (from Streamlit's dashboard guidance and data-storytelling practice):
* **Answer first.** Every page follows one template: page header (data context · title · the question the
  page answers · method badges) → toolbar (filters in one bordered row) → **Key findings** band (3–4
  sentences generated from the data) → KPI tiles → panels → details on demand (expanders).
* **Active titles.** Each chart sits in a panel whose title states what the chart shows (e.g. "Arsenal
  finish 1st most often (73 % of simulations)"); the subtitle says how to read it. Plotly titles were
  removed from charts in panels.
* **One global filter.** A sidebar *Focus team* drives every page (Home KPIs, profiles, compatibility,
  chemistry, formation, team style, xG, league highlight). Per-page team pickers were removed; the
  player picker remembers the last player across pages.
* **Theme over CSS hacks.** Custom CSS styles only SquadSync's own classes and keyed containers.

| File | Change |
|---|---|
| `app/ui.py` | Rewritten design system: `page_header`, `context`, `toolbar`, `takeaways`, `kpis` (native bordered `st.metric` with sparklines), `panel`, `section`, `details`, `focus_team`, `pick_player`, `page_link`, `ordinal` |
| `app/streamlit_app.py` | Sidebar *Focus team* selector; Home icon |
| `.streamlit/config.toml` | Page top / bottom padding |
| `src/viz/pitch.py` | `style_figure`: compact margins for untitled charts inside panels (extra side room for radar labels) |
| `app/views/overview.py` | Home: focus-team KPIs with sparklines and league-average deltas, "What the models found" band from the saved metrics, module cards with equal heights, match timeline with an active title |
| `app/views/player_profile.py` | Key findings (strongest / weakest per-90 area, best observed partner, most similar player), percentile bars coloured at the peer median, similar players and best-fitting team-mates panels |
| `app/views/compatibility.py` | Five tabs (Partners · Similar ≠ compatible · Pair synergy · Passing-link GCN · Model evidence); findings bands; tables, inspector and squad matrix in panels |
| `app/views/chemistry.py` | Findings (most involved, key bridge, structural keystone, strongest link); removal scenario defaults to the keystone; tabs for importance, links, removal and season-model context |
| `app/views/formation.py` | Findings (recommendation, robustness, runner-up gap, opponent rules); an explicit notice when the focus team has no full XI |
| `app/views/team_style.py` | Focus team vs "Compare with"; the three biggest percentile gaps as findings |
| `app/views/xg.py` | Tabs Shot explorer · Model evidence · Model probe; findings for both |
| `app/views/current_season.py` | Findings (title favourite, focus projection, relegation risk, biggest projected climb); evaluation verdicts as findings; the "market is better" note now shows only when the bootstrap interval says so |
| `app/views/replication.py` | Findings (claims that replicate / changed), forest plots in panels |
| `src/models/formation/engine.py` | Confidence note said "opponent profile from only N matches (both vs the same team)" for every dataset, which is false on a full league season. Now: "opponent profile from N matches", with "(very few: weak evidence)" below 5 |

Status: implemented and tested — headless run of every page and every select / radio widget on both
datasets (0 failures), entry-point checks (dataset switch, Fan mode, objective, xG size, calibration
radio), Fan-mode run of every page, the formation "no full XI" path, and 28 unit tests pass. Browser check
at 1440 × 900 on the Premier League dataset: every page's default view plus the Synergy, Model evidence
and League evaluation tabs; automated chart title / legend overlap check on Home, Compatibility, xG and
Chemistry (0 overlaps). The Leverkusen dataset was checked headlessly only in this round.

## Phase A (2026-12-14): four leagues, data quality, expected threat, scouting

Work on branch `feature/phase-a-big5`. Results and methods: METHODOLOGY §12. No existing model,
artifact or page was retrained or removed; the per-dataset pipeline is unchanged except for the
team-name fix below.

| File | Change |
|---|---|
| `src/config.py` | Datasets `laliga_2015_16`, `seriea_2015_16`, `ligue1_2015_16`; `BIG_LEAGUES_2015_16` |
| `src/data/statsbomb_open.py` | `canonical_team_names`: StatsBomb's Ligue 1 events say "Marseille" / "Caen" while the match file says "Olympique de Marseille" / "Stade Malherbe Caen"; names are now unified by team ID. Found by the data-quality check (14 score mismatches, 20 team-matches without starters); the Premier League, La Liga and Serie A tables are unaffected and were not rebuilt |
| `src/data/build_event_tables.py`, `src/features/interaction_features.py` | Call `canonical_team_names` |
| `src/data/data_quality.py` *(new)* | 21 checks per league + cross-league checks → `docs/DATA_QUALITY.md`, `artifacts/data_quality/report.json` |
| `src/data/multi_league.py` *(new)* | Loader that stacks the leagues' tables with `league_key` / `league` and refuses shared match IDs |
| `src/features/actions.py` *(new)* | One row per pass / carry / shot with start, end, outcome, set-piece flag, xG, xA → `data/processed/datasets/<key>/actions.parquet` (git-ignored) |
| `src/models/value/xt.py` *(new)* | Expected threat, leave-one-league-out AUC vs distance to goal, split-half reliability, player ratings, team xT tables → `artifacts/cross_league/value/` |
| `src/models/scouting/fingerprint.py` *(new)* | Style fingerprints, autumn → spring re-identification test, cross-league movers, team style PCA → `artifacts/cross_league/scouting/` |
| `app/cross_league.py` *(new)* | Cached readers for the four-league artifacts; look-alike search |
| `app/views/scout.py`, `threat.py`, `league_dna.py`, `data_quality.py` *(new)* | New pages (section *Four leagues · 2015/16*; Data quality under Research). They do not depend on the sidebar dataset switch and are exempt from its missing-artifact guard |
| `app/streamlit_app.py` | Registers the four pages |
| `tests/test_core.py` | 8 new tests: goal counting, on-pitch sweep, missing fixtures, cross-league loader, xT value iteration on a 2-cell pitch, xT exclusions and move values, re-identification ranks, artifact consistency (36 pass) |
| `docs/DATA.md`, `docs/DATA_QUALITY.md` *(new)*, `docs/ROADMAP.md` *(new)*, `docs/METHODOLOGY.md` §12, `README.md`, project working rules *(new; kept local since 2026-12-15)* | Documentation |

Status: implemented and tested — 36 unit tests pass; headless `streamlit.testing` run of all 13 pages
(0 exceptions); browser check at 1440 × 900 of the four new pages' default views (Premier League
dataset in the sidebar, Arsenal as focus team). Not yet checked: every widget combination of the new
pages, and Fan mode on them.

### Phase A, second round (2026-12-14)

| File | Change |
|---|---|
| `src/features/match_timeline.py` *(new)* | Per-match xT by playing minute, shots and goals (own goals from the raw events) → `artifacts/cross_league/matches/` (2 MB) |
| `app/views/threat.py` | *Match story*: xT momentum (3-minute bins, goals and half-time marked) and cumulative xG race for any match of the focus team; zones described in words ("left half-space, final third") |
| `app/views/scout.py` | Head-to-head with any player of the same group (defaults to the closest match), biggest percentile gaps, side-by-side touch-zone maps with overlap; radar labels no longer clipped |
| `app/views/overview.py` | Four Home cards for the new pages, with headline numbers read from the artifacts |
| `app/cross_league.py`, `app/ui.py` | Timeline readers; `.ss-note` text style |
| `tests/test_core.py` | Clock labels; timeline goals = official score in all 1,517 matches (38 tests pass) |

Status: implemented and tested — 38 unit tests; headless run of all 13 pages and 22 widget combinations
of the new pages (league / group / minutes filters, other-leagues toggle, every grid source, every 9th
team, every 6th match of a team, every 7th team on League DNA, Fan mode); browser check of the new
sections at 1440 × 900.

### Phase A, third round (2026-12-14)

| File | Change |
|---|---|
| `app/views/recruit.py` *(new)* | *Replace a player*: shortlist, fit map (player similarity vs team-style similarity), percentile gaps, touch-zone maps, CSV download |
| `src/features/pair_threat.py` *(new)* | xT per passer → receiver pair and mean player locations → `artifacts/cross_league/value/pair_threat.parquet`, `player_spots.parquet` (0.7 MB) |
| `app/views/threat.py` | Threat network of the selected team with a top-connections table; labels placed without overlap |
| `app/views/scout.py` | Full ranking table of the filtered players with CSV download |
| `app/cross_league.py` | `team_similarity`, readers for the pair tables |
| `app/streamlit_app.py` | Registers *Replace a player*; the dataset-independent pages are listed in one set |
| `tests/test_core.py` | Pair-threat pass filter (39 tests pass) |

Status: implemented and tested — 39 unit tests; headless run of all 14 pages and 29 widget combinations
(adds: every 8th buying team, every departing Arsenal player, single-league search, minutes and weight
extremes, last shortlisted candidate, Fan mode); browser check of the new page and the threat network at
1440 × 900.

### Phase A, fourth round (2026-12-14)

| File | Change |
|---|---|
| `app/views/scout.py` | *Form across the season*: xT per match and a rolling 5-match xT per 90 against the position-group median, with the player's best spell named |
| `src/models/scouting/fingerprint.py` | Also writes `player_matches.parquet` (per player and match: minutes, xT, npxG, xA); all other outputs byte-identical |
| `src/features/match_timeline.py`, `app/views/threat.py` | Goal labels and shot hovers use StatsBomb nicknames: the last word of the legal name gave "Cuccittini" for Messi and "Junior" for Neymar |
| `app/views/{scout,recruit,threat,league_dna,data_quality}.py` | Plain-language explanations shown in Fan mode |
| `docs/DEMO.md` *(new)* | 8-minute demo script and likely examiner questions; every number checked against the artifacts |

Status: implemented and tested — 39 unit tests; headless run of all 14 pages and 29 widget combinations; Fan-mode
notes checked to appear in Fan mode and not in Analyst mode; browser check of the form chart.

### Phase A, fifth round (2026-12-14)

| File | Change |
|---|---|
| `src/models/scouting/fingerprint.py` | `team_style_test`: exploratory check of the recruitment page's team-style hypothesis on the 19 league movers → `reid.json["team_style_hypothesis"]`: Spearman 0.15, 95 % CI [−0.36, 0.61], inconclusive. Other outputs unchanged |
| `app/views/recruit.py` | The limitation note reports that check |
| `app/streamlit_app.py` | Sidebar shows all 14 pages (no "View more" fold) |
| `tests/test_core.py` | `team_style_test` recovers a perfect monotone relation (40 tests pass) |

### Phase A, sixth round (2026-12-14)

| File | Change |
|---|---|
| `src/models/scouting/roles.py` *(new)* | Role classifier (8 outfield roles) on the fingerprint, 5-fold GroupKFold by player, majority and location-only baselines, bootstrap CIs → `roles.json`, `role_probs.parquet` (out-of-fold). A first run used sklearn's `log_loss` with role-ordered probability columns (it assumes sorted labels) and reported impossible log losses; fixed by scoring the true-class probability directly (unit test added) |
| `app/views/scout.py` | Role panel next to the form chart: out-of-fold role probabilities and the model evidence |
| `docs/METHODOLOGY.md` §12.3, `README.md`, `docs/DATA.md`, `docs/ROADMAP.md` | Role results and commands |
| `tests/test_core.py` | Role metric test (41 pass) |

### Phase A, seventh round (2026-12-14)

| File | Change |
|---|---|
| `app/views/recruit.py` | *Same role only* toggle: keep candidates listed in the departing player's role (wing-backs = full-backs), not just the same position group |
| `docs/DEMO.md` | Role classifier results and the new toggle in the click path and the examiner questions |

Status: implemented and tested — 41 unit tests; headless run of all 14 pages; 32 widget combinations including
the toggle for every departing Arsenal player, every 5th buying team and an empty result; browser check.

### Phase A, eighth round (2026-12-15)

| File | Change |
|---|---|
| `src/features/match_timeline.py` | Shots also store x, y, play pattern, set piece and under-pressure |
| `src/features/game_state.py` *(new)* | Score state per team and minute; threat share and xG by state; within-team and within-match comparisons with bootstrap CIs → `game_state.parquet`, `game_state.json`. A first version mirrored the state wrongly for shots *against* and failed its own consistency check (shots against ≠ all shots); fixed before saving |
| `app/views/opponent.py` *(new)* | *Opposition report* page (nav: Four leagues): season story, shot maps for / against, xG by possession origin, game-state chart, threat network, key players, Markdown download |
| `app/views/scout.py` | Player shot map and shot volume × quality map |
| `app/cross_league.py` | Loaders for game state and shot summaries; match-timeline and game-state caches keyed by file modification time, so a rebuilt artifact shows without a server restart (the running server had served the old shots table) |
| `src/viz/pitch.py` | `vertical_half_pitch` uses `constrain="domain"`: Plotly had widened both axis ranges on first render and drawn the half pitch at a third of its size (also affects the xG and Player profile shot maps) |
| `app/streamlit_app.py`, `app/views/overview.py` | New page in the nav and a Home card |
| `tests/test_core.py` | Game-state minutes and shot states; league table and shot origin (43 pass) |

### Phase A, ninth round (2026-12-15)

| File | Change |
|---|---|
| `src/models/value/expected_points.py` *(new)* | xPts per match (exact Poisson-binomial over shot xG) and the first-half → second-half predictive test → `expected_points.parquet`, `expected_points.json` |
| `app/views/xpts.py` *(new)* | *Expected points* page: points vs xPts per league, cumulative race, predictive test with CIs, table with CSV export |
| `app/views/opponent.py` | Matchup panel (your attack vs their defence by possession origin, head to head with xG); the page opens on the focus team's best-placed rival |
| `src/models/scouting/embedding.py` *(new)*, `app/views/universe.py` *(new)* | *Player universe* page: t-SNE map with trustworthiness and recall@10, look-alike links, colour by role / league / xT; left- vs right-sided defenders found and checked |
| `app/cross_league.py`, `app/streamlit_app.py`, `app/views/overview.py` | Loaders, nav entries and Home cards |
| `tests/test_core.py` | xPts goal distribution and outcome probabilities; map recall (45 pass) |

### Phase A, tenth round (2026-12-15)

| File | Change |
|---|---|
| `app/views/match.py` *(new)* | *Match centre*: scoreboard with xG and result probabilities, takeaways, momentum, xG race, both teams' shots on one pitch, top players by xT, goals and shots table |
| `app/views/overview.py` | Home cards for Replace a player and Match centre; headline numbers for the new pages read from the artifacts |
| `app/streamlit_app.py` | Nav entry (18 pages) |

Status: implemented and tested — 45 unit tests; headless run of all 18 pages; widget combinations for every
new page (every league, all teams, every 40th Premier League match, a small team); browser check at 1440 × 900.

### Phase A, eleventh round (2026-12-15)

| File | Change |
|---|---|
| `src/features/regains.py` *(new)* | Ball-regain proxy (first action of each open-play possession) per team on a 12 × 8 grid, regain height, high regains; corners and free kicks taken and faced with xG; construct check against PPDA |
| `app/views/opponent.py` | Regain map (difference from the league's average team) and set-piece index chart; both added to the Markdown report |
| `app/cross_league.py` | `regains()` loader (mtime-keyed cache) |
| `app/streamlit_app.py` | Four-league pages split into "players" and "teams & matches" sections |
| `tests/test_core.py` | Test for the possession-start rule, the grid and set-piece counts |

Result: regain height vs PPDA r = -0.451 [-0.622, -0.236]
(80 teams). Status: implemented and tested (proxy, labelled as such on the page).

### Phase A, twelfth round (2026-12-15)

| File | Change |
|---|---|
| `src/models/value/season_sim.py` *(new, module in round 11)* | 10,000 replays per league from the shots' xG; position probabilities, title / top-four / bottom-three shares, points interval |
| `app/views/xpts.py` | Replay heatmap (team × final position, actual finish marked) and a per-team caption |
| `app/cross_league.py` | `season_sim()` loader |
| `app/views/overview.py` | Home: second findings strip, "What the four-league analysis found" (xT vs distance, fingerprint re-identification, score effects, season replays), read from the artifacts |

Result: actual champions' share of replayed titles — Leicester City 9.3 %; Barcelona 91.1 %; Paris Saint-Germain 94.9 %; Juventus 58.4 %. Status: implemented and tested.

### Phase A, thirteenth round (2026-12-15)

| File | Change |
|---|---|
| `app/views/match.py` | Match centre: "Download match report (Markdown)" — score, xG, result probabilities from the shots, minutes in front, goals, top 10 players by xT, every shot with how the possession began |

Checked on Leicester 2–5 Arsenal (26 Sep 2015): scorers and minutes as in the event data (Vardy 13′ and 89′,
Walcott 18′, Sánchez 33′ 57′ 81′, Giroud 90+3′). Status: implemented and tested.

### Phase A, fourteenth round (2026-12-15)

| File | Change |
|---|---|
| `run_pipeline.py` | `--four-leagues` runs the twelve Phase A analysis steps in dependency order, then the tests; `--dry-run` prints the steps without running them |
| `README.md`, `docs/DATA.md` | The one-command rebuild |

Checked with `--dry-run` (both modes) and that every listed module exists; the full rebuild was not re-run
(all artifacts are current). Status: implemented, dry-run tested.

### Recent Premier League seasons (2026-12-15)

Asked for: recent Arsenal / Premier League data instead of only 2015/16. Sources checked first (§13 of
METHODOLOGY): StatsBomb Open Data has no recent men's Premier League season; the FPL API's terms forbid
automated extraction, so it is not used; football-data.co.uk (already used locally) covers every season.

| File | Change |
|---|---|
| `src/models/match_outcome/club_seasons.py` *(new)* | Season table per club 2015/16 → current; repeatability and second-half prediction checks |
| `app/views/club_seasons.py` *(new)* | Page *Club seasons 2015–2027*: points per game with position and market expectation, shot shares with league range, for/against per match, PDO, the two checks, current-season match log, CSV download |
| `app/data_access.py` | `read_csv` / `read_json` cache keyed by file mtime (rebuilt files show without a restart); `team_results()` |
| `app/streamlit_app.py` | Section "Premier League · recent" (19 pages) |
| `tests/test_core.py` | Test of the aggregation, positions, shares, PDO and halves |
| data refresh | football-data.co.uk current season re-downloaded (results through 2026-12-06); Dixon-Coles refitted |

All outputs stay in `artifacts/match_outcome/` (git-ignored). Status: implemented and tested.

### Fan and analyst views, Learn page, five leagues (2026-12-15)

Asked for: an app a normal fan can enjoy without being overwhelmed, that still teaches an analyst what they
need, with better data where possible.

| File | Change |
|---|---|
| `app/streamlit_app.py` | Fan / Analyst switch (Fan by default; `?mode=analyst`); a nine-page fan menu in plain language; dataset selector and build status only in the Analyst view; sidebar collapses on phones |
| `app/views/overview.py` | Fan Home: this season for any of 96 clubs in the five leagues (position, points, record, last five; title and top-four chances for the Premier League), seven question cards, five "Did you know?" facts from the artifacts, a jump straight to the club's history |
| `app/views/learn.py` *(new)* | *Learn the numbers*: 22 terms, each with a plain line, the method, a validation sentence built from the artifacts, a caveat and page links; search and topic filter |
| `src/data/football_data_uk.py` | `--league` and `--all-leagues` (E0, SP1, I1, D1, F1); one request per second; abbreviated club names spelled out; Premier League files unchanged |
| `src/models/match_outcome/club_seasons.py` | Every league on disk; season length 2 × (clubs − 1); curtailed seasons (Ligue 1 2019/20) flagged and ranked on points per game; gaps in the source left out of ratios; per-league and pooled checks |
| `app/views/club_seasons.py` | League pills, club defaults to the league's current leader, tests on the league or on all five, † for stopped seasons, robust match log, deductions and tie-breaker caveats |
| `app/data_access.py` | `team_results(league)` |
| `tests/test_core.py` | Test for 18-club seasons and curtailed ranking (49 tests) |

Checked: 49 tests pass; every page runs headless in both views with no exceptions; 54 widget cases including
all 167 clubs of the five leagues on Club seasons; browser check at 1440 px and 375 px. Computed champions of
every completed season match the real ones in all five leagues. Data stay local. Status: implemented and tested.

### Title race for all five leagues (2026-12-15)

Asked for: the "Table & title race" page for La Liga, Serie A, the Bundesliga and Ligue 1, not only the
Premier League.

| File | Change |
|---|---|
| `src/models/match_outcome/dixon_coles.py` | `--league` and `--all-leagues`; each league tuned, tested and simulated on its own matches; outputs in `artifacts/match_outcome/{league}/` (Premier League folder unchanged); relegation places per league (bottom 3, or bottom 2 plus a play-off place in the 18-club leagues) and a new `p_playoff`; promoted-team check allows 2 or 3 where a play-off decides; a test match without odds would be dropped from every model's score |
| `app/views/current_season.py` | League pills; header, table, KPIs and caveats follow the league; Play-off column where it exists; table height follows the number of clubs; head-to-head caveat for La Liga and Serie A; new "Same model, five leagues" panel on Model evaluation |
| `app/views/overview.py` | Home shows title and top-four chances for every club with a simulation and opens that league's title race with the club highlighted |
| `app/views/learn.py` | Dixon-Coles validation sentence covers every league built; links renamed "Title race" |
| `app/ui.py` | `sticky_choice`: clicking the selected league pill again no longer clears it (also used on Club seasons); `chance`: a small simulated chance shows as "<1 %", never "0 %" |
| `app/data_access.py` | `match_outcome(name, league)`, `results(league)`, `leagues_with_model()`, one `LEAGUE_NAMES` |
| `app/streamlit_app.py` | Fan section "This season"; analyst section "Big five · recent", page "Title race 2026/27" |
| `tests/test_core.py` | Relegation and play-off places in the simulation (50 tests) |

Checked: re-running the Premier League with the new code reproduced every earlier Premier League artifact
exactly; title, top-4, relegation and play-off probabilities sum to 1, 4, 3 (or 2) and 1 in every league; each
league's current table equals the Club seasons table; every page runs headless in both views with no exceptions;
all 96 clubs highlighted on the title race and picked on Home, all 167 clubs on Club seasons, the league pill
kept when clicked twice; browser check at 1440 px and 375 px. Results: Dixon-Coles beats the base rate and trails the
bookmakers in all five leagues (`docs/METHODOLOGY.md` §10.1). Data and artifacts stay local. Status:
implemented and tested.

### Title race over time (2026-12-15)

Asked for: a graph of how the title race moved, week by week.

| File | Change |
|---|---|
| `src/models/match_outcome/title_race_history.py` *(new)* | Before every week of 2026/27 and of 2023/24–2025/26: refit on earlier results only, table at that moment, 4,000 simulations of the rest; a table-only ablation (every club equal); Brier scores against the final tables with a bootstrap over league-seasons; reliability tables; how early each champion was seen. The current point reproduces the main simulation exactly (asserted) |
| `app/views/current_season.py` | New tab *Title race over time*: season and metric pills, one line per club that reached 5 %, key findings, a calibration sentence for fans, validation tables and a reliability chart for analysts |
| `app/views/overview.py` | "Did you know?": the least expected champion of the replayed seasons |
| `app/views/learn.py` | New terms "Title odds, week by week" and "Brier score" (24 terms) |
| `tests/test_core.py` | Snapshot table and fixtures use only earlier results; Brier and champion story on a toy season (51 tests) |
| docs | METHODOLOGY §10 and §10.1 refreshed to results through 2026-12-13/14 (same conclusions); new §10.2; DATA, README, DEMO |

Checked: 51 tests pass; every league × season × metric (60 combinations) in both views headless without
errors; the season and metric pills keep their value when clicked twice; browser check. Result: calibrated
(about 80 % → 79 %), ratings better than the table alone for top 4 and relegation, title not
distinguishable over 15 seasons. Data and artifacts stay local. Status: implemented and tested.

### Fan view cleaned up (2026-12-15)

Asked for: a fan view that is less overwhelming (after an outsider review: too much text and jargon, too many
charts per page, three overlapping player pages).

| File | Change |
|---|---|
| `app/ui.py` | `is_fan()`; `more()`: in the Fan view a closed expander whose content is only computed when opened (Analyst view: shown as before); `limitation()` becomes a closed "How far can you trust this?" line for fans; links to the three old player pages lead fans to *Players* |
| `app/views/players.py` *(new, Fan view only)* | One *Players* page with three lazily computed tabs: Find a player (plain key findings, percentile pizza of 11 measures said as "top x %", the 8 closest styles, "More" with the old Scout charts), Replace a player, Player map |
| `app/views/recruit.py`, `universe.py` | Split into header and body so the Players tabs can reuse them; fans: ranking by style similarity only (no team-style weight), fewer filters, plain findings |
| `app/views/match.py`, `xpts.py`, `club_seasons.py` | Fans: plain key findings, one main chart (or two side by side), the rest behind "More" |
| `app/views/current_season.py` | Fans: no Model evaluation tab; the test result in one sentence |
| `app/views/overview.py`, `app/streamlit_app.py` | Fan menu 9 → 7 pages; Home cards 7 → 6 (three per row); two "Did you know?" facts without "r" and "threat share" |
| `tests/test_core.py` | Pizza: "top x %" wording and every measure drawn (52 tests) |

Checked: 52 tests pass; every page headless in both views without errors; in the Fan view every "More" box
opened, every Players tab, four players and a second league without errors; browser check at 1440 px and
375 px (pizza labels inside the chart). The Analyst view keeps its layout and numbers (one added sentence on
Replace a player: the team-style idea is a hypothesis). Status: implemented and tested.

