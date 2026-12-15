# SquadSync — data card

Last checked: **2026-12-06** (updated for Phase 1b the same day). This file says what data SquadSync uses, where it comes from, what each
source is allowed to be used for, how to rebuild it, and what it can **not** measure.

## 1. Sources in use

| Layer | Source | Coverage | Granularity | Used by | Terms |
|---|---|---|---|---|---|
| **A. Event data — default** | [StatsBomb Open Data](https://github.com/statsbomb/open-data) | 1. Bundesliga 2023/24, all 34 Bayer Leverkusen matches (both teams) | every event (passes, shots, carries, pressures…), lineups, 360-style shot freeze-frames | all current models and the dashboard | non-commercial; attribute "Data provided by StatsBomb" |
| **B. Event data — full league** *(new)* | StatsBomb Open Data | **Premier League 2015/16, all 380 matches, 20 teams** (includes Arsenal) | same as A | dataset switch `epl_2015_16`: every model retrained on it (2026-12-06, `docs/METHODOLOGY.md` §8); **default dataset of the dashboard** | same as A |
| **B2. Event data — four leagues** *(Phase A, 2026-12-14)* | StatsBomb Open Data | 2015/16 full seasons: Premier League (380), **La Liga (380), Serie A (380), Ligue 1 (377 of 380 — StatsBomb did not release 3)**; 80 teams. Counts and checks: [`DATA_QUALITY.md`](DATA_QUALITY.md) | same as A | dataset switches `laliga_2015_16`, `seriea_2015_16`, `ligue1_2015_16`; cross-league loader `src/data/multi_league.py`. Used by the cross-league value and scouting models (xT, fingerprints, team style; METHODOLOGY §12) and the dashboard's *Four leagues* pages. The per-dataset deep-learning models are **not trained on them yet** (Phases B–C, `docs/ROADMAP.md`), so the sidebar's dataset switch does not list them | same as A |
| C. xG training pool | StatsBomb Open Data | 11 men's competitions (see `src/config.py`); the selected primary competition is always excluded (for `epl_2015_16`: 10 competitions, 1,485 matches, 36,442 shots). Note: StatsBomb's 1. Bundesliga 2015/16 release is Leverkusen's 34 matches only | shots + freeze-frames | neural xG | same as A |
| **D2. Match results — other leagues** *(new 2026-12-15)* | [football-data.co.uk](https://www.football-data.co.uk/data.php) | **La Liga, Serie A, Bundesliga, Ligue 1, 2015/16 → 2026/27**: 4,342 / 4,330 / 3,483 / 3,983 matches, results through 2026-12-13/14 (counts refreshed 2026-12-15) | same columns as D (one Bundesliga and one Ligue 1 match without shot counts, one Serie A match without odds) | Club seasons page (`docs/METHODOLOGY.md` §13.1); Dixon-Coles title race per league (§10.1) and its week-by-week history (§10.2) | same terms as D → **keep local** |
| **D. Match results — current** *(new)* | [football-data.co.uk](https://www.football-data.co.uk/englandm.php) | **Premier League 2015/16 → 2026/27**: 4,330 matches, latest **2026-12-14** (150 matches of 2026/27; counts refreshed 2026-12-15) | one row per match: score, half-time score, referee, shots, shots on target, fouls, corners, cards, betting odds; per-team xG from 2026/27 only | Dixon-Coles match model, current table, season simulation (`docs/METHODOLOGY.md` §10); dashboard page "Title race 2026/27" (called "Premier League 2026/27" until 2026-12-15) | "free" but "All Rights Reserved", no redistribution licence → **keep local, do not commit or republish**; attribute football-data.co.uk |

### Which season is used for what, and why
* **Deep models (GCN, R-GCN, compatibility, xG, formation)** need *event* data: who passed to whom,
  where, under what pressure. The only free and legally usable full-season Premier League event data
  is StatsBomb's **2015/16** release. No free event data exists for 2025/26 or 2026/27; it is sold by
  Opta / StatsBomb / Wyscout-type providers. These outputs must therefore be labelled
  **historical (2015/16)**.
* **Current-season context** (results, form, shots, odds, and xG from 2026/27) comes from layer D,
  which is updated by the site roughly weekly. It has no players, passes or locations, so it cannot
  feed passing networks or player compatibility.

### Coverage details of layer D (checked 2026-12-06)
| Column group | 2015/16–2018/19 | 2019/20–2024/25 | 2025/26 | 2026/27 |
|---|---|---|---|---|
| score, HT score, referee, shots, SOT, fouls, corners, cards | ✓ | ✓ | ✓ | ✓ |
| market-average pre-match odds (`odds_avg_*`) | ✓ | ✓ | ✓ | ✓ |
| closing odds (`odds_close_avg_*`), kick-off time | — | ✓ | ✓ | ✓ |
| Pinnacle odds | ✓ | ✓ | 55 % of matches | — |
| per-team xG (`home_xg`, `away_xg`) | — | — | — | ✓ |

The site does not name its xG provider, so that xG is a **third-party estimate, not comparable with
StatsBomb xG**, and it exists for one partial season only.

## 2. Choosing the event dataset

Every module reads `PROCESSED_DIR` and writes `ARTIFACTS_DIR` from `src/config.py`. The environment
variable `SQUADSYNC_DATASET` selects which dataset they point to:

| `SQUADSYNC_DATASET` | Tables | Models / figures |
|---|---|---|
| *(unset)* = `leverkusen_2023_24` | `data/processed/` (original location) | `artifacts/`, `reports/figures/` |
| `epl_2015_16` | `data/processed/datasets/epl_2015_16/` | `artifacts/datasets/epl_2015_16/`, `reports/figures/datasets/epl_2015_16/` |
| `arsenal_2003_04` | `data/processed/datasets/arsenal_2003_04/` | `artifacts/datasets/arsenal_2003_04/` … |

Datasets never overwrite each other, and the default reproduces the original pipeline unchanged.

The **dashboard** is the one exception to that default: if `SQUADSYNC_DATASET` is not set when it is
launched, it opens on `epl_2015_16` (the full league), and the sidebar selector switches between the
two datasets that have artifacts. Command-line scripts keep the Leverkusen default.

## 3. Build and update commands (Windows PowerShell, from the project root)

```powershell
.\venv\Scripts\Activate.ps1
```

Premier League 2015/16 event tables (first run downloads 380 matches, about 2 minutes on a fast connection; raw JSON is cached in `data/raw/statsbomb/`):

```powershell
$env:SQUADSYNC_DATASET = "epl_2015_16"
```

```powershell
python -m src.data.build_event_tables --xg-pool none --workers 8
```

```powershell
python -m src.features.interaction_features
```

xG training pool for this dataset, cut from the default dataset's pool (no download; PL 2015/16 removed because it is the external test set):

```powershell
python -m src.data.build_event_tables --derive-pool
```

La Liga, Serie A and Ligue 1 2015/16 (Phase A): the same two commands with another dataset key. The
first run downloads about 1,140 matches (~2.5 GB of raw JSON, ~10 minutes); later runs read the cache.

```powershell
foreach ($ds in "laliga_2015_16", "seriea_2015_16", "ligue1_2015_16") { $env:SQUADSYNC_DATASET = $ds; python -m src.data.build_event_tables --xg-pool none --workers 8; python -m src.data.build_event_tables --derive-pool }
```

Data-quality report for the four leagues (writes `docs/DATA_QUALITY.md` and `artifacts/data_quality/report.json`):

```powershell
python -m src.data.data_quality
```

Cross-league actions, expected threat and style fingerprints (about 3 minutes in all; artifacts in
`artifacts/cross_league/`):

```powershell
python -m src.features.actions
```

```powershell
python -m src.models.value.xt
```

```powershell
python -m src.models.scouting.fingerprint
```

```powershell
python -m src.models.scouting.roles
```

```powershell
python -m src.features.match_timeline
python -m src.features.game_state
python -m src.models.value.expected_points
python -m src.models.scouting.embedding
python -m src.features.regains
python -m src.models.value.season_sim
```

All of the above (data quality to season replays, then the tests) in dependency order:

```powershell
python run_pipeline.py --four-leagues
```

```powershell
python -m src.features.pair_threat
```

Go back to the default dataset in the same window:

```powershell
Remove-Item Env:SQUADSYNC_DATASET
```

Current-season match results (re-run weekly; only the current season is re-downloaded):

```powershell
python -m src.data.football_data_uk
```

The same for all five leagues (adds La Liga SP1, Serie A I1, Bundesliga D1, Ligue 1 F1; about 60 files, one
request per second; files `{laliga,seriea,bundesliga,ligue1}_matches.csv`, `_team_matches.csv`, `_manifest.json`):

```powershell
python -m src.data.football_data_uk --all-leagues
```

Longer history, or force a re-download of every season:

```powershell
python -m src.data.football_data_uk --first-season 2005 --refresh
```

Refit the match model, the current table and the season simulation after each update (dataset-independent;
the Premier League alone with no flag, all five leagues with `--all-leagues`, about a minute):

```powershell
python -m src.models.match_outcome.dixon_coles --all-leagues
```

The title race week by week, current season and the finished 2023/24–2025/26 seasons replayed with only the
results known at the time (about 1.5 minutes; after the command above):

```powershell
python -m src.models.match_outcome.title_race_history --all-leagues
```

Club seasons 2015/16 → current (page *Club seasons 2015–2027*; seconds):

```powershell
python -m src.models.match_outcome.club_seasons
```

## 4. Tables

### Layer B — `data/processed/datasets/epl_2015_16/` (built 2026-12-06)
| Table | Rows | Notes |
|---|---|---|
| `matches.csv` | 380 | 20 teams × 38 |
| `passes.csv` | 368,619 | |
| `shots.csv` | 9,908 | penalty shoot-outs excluded |
| `shot_freeze_frames.csv` | 126,489 | |
| `appearances.csv` | 12,639 | repaired stints (red cards, stoppage time) |
| `formations.csv` | 1,385 | |
| `team_match_stats.csv`, `team_match_summary.csv` | 760 each | |
| `player_multi_match.csv` | 10,469 | same columns as the original Leverkusen file |
| `player_features.csv` | 460 | players with ≥ 180 minutes, per-90 features |
| `player_match_roles.csv` | 10,450 | event-derived role profile per player-match |
| `pair_match_directed.csv` | 81,118 | directed teammate interactions per match |
| `pair_match_joint.csv` | 49,334 | teammate pairs per match (≈ 65 per team-match) |
| `data_manifest.json` | — | dataset key, label, build time |

`player_multi_match.csv` for non-default datasets is built from raw JSON by
`src/data/event_tables.extract_player_match_stats`, not by the original `build_player_dataset.py`
(which needs statsbombpy and is hard-wired to Leverkusen). On a Leverkusen match it was checked
against the original output: every count column and xG are identical; minutes are on average about
5 higher, because they are measured from the actual stints including stoppage time instead of
whole-minute substitution arithmetic.

**Player names.** The raw JSON spells five 2015/16 players differently across matches
(e.g. "N''Golo Kanté" with a doubled apostrophe in some files, "Fernando Luiz Rosa" / "Roza").
Grouping by (player_id, name) would split each into two players, so the build maps every
player_id to one spelling (doubled apostrophes collapsed, then the most frequent spelling;
`event_tables.canonical_player_names`). Only names change; ids and statistics do not. The
default Leverkusen tables have no such variants.

**xG pool consistency check.** The 9,908 PL 2015/16 shots built for this dataset were compared
with the same shots inside the default dataset's xG pool (built in November 2026 by the same
code): all 9,908 matched by shot id, with identical location, distance, angle, freeze-frame
features, StatsBomb xG and outcome.

### Layer D — `data/processed/match_results/`
| Table | Rows | Notes |
|---|---|---|
| `epl_matches.csv` | 4,310 | one row per match; `match_key` = date\|home\|away |
| `epl_team_matches.csv` | 8,620 | one row per team per match, with points, W/D/L and market probabilities (overround removed) |
| `manifest.json` | — | seasons, last match date, column availability, terms |

Team names are mapped to StatsBomb spelling (e.g. "Man United" → "Manchester United"), so 2015/16
joins directly to layer B.

**Derived files stay local too.** Everything built from layer D — `artifacts/match_outcome/`
(ratings, predictions, table, simulation; one subfolder per league other than the Premier League) — is
listed in `.gitignore`, for the same reason as the raw files: no redistribution licence. A fresh clone
therefore shows the "Title race 2026/27" page only after the commands above have been run.

## 5. Validation performed (2026-12-06)
* **Cross-source check:** all 380 StatsBomb 2015/16 matches join to football-data.co.uk on
  home team + away team, with **0 date mismatches and 0 score mismatches**.
* **Known final tables reproduced from layer D:** 2015/16 Leicester City 81 pts, Arsenal 71;
  2023/24 Manchester City 91, Arsenal 89; 2024/25 Liverpool 84, Arsenal 74.
* Every finished season has exactly 380 matches and 20 teams; no duplicate matches; full-time result
  code agrees with the score in every row.
* Automated tests (`tests/test_core.py`): default dataset keeps the original folders; another dataset
  is isolated and excluded from its own xG pool; player-stat extractor counts and shoot-out
  exclusion; football-data parsing (two date formats, team mapping, points, probabilities sum to 1);
  completeness of the built match tables.

## 6. What this data cannot measure
* **No tracking data.** Off-ball runs, defensive shape between events, pressing intensity and
  physical output are not observed. "Runner" and "pressing" features are **event-derived proxies**
  and are labelled as such.
* Freeze-frames are used only at shot moments; the pipeline does not use StatsBomb 360 frames.
* Layer D is match-level only: no players, no locations.
* Annotator judgements (e.g. "under pressure", body part, shot technique) come from StatsBomb's
  collectors and are not independently verified.
* 2015/16 is historical. Results on it must not be presented as describing current squads.

## 7. Sources considered and not used (yet)
| Source | Why not |
|---|---|
| [Impect open data](https://github.com/ImpectAPI/open-data) — Bundesliga 2023/24, 306 matches, event data | Most recent free full-season event data, but its terms forbid sharing the data with any external party. That conflicts with a team project shared over GitHub. **Needs the team's explicit decision before download.** |
| OpenPlay "41.6 M events" dumps | Provenance and licence of the events are unclear. |
| FBref advanced stats | Removed on 20 Jan 2026 after the data agreement ended ([report](https://awfulannouncing.com/soccer/sports-reference-pulls-advanced-data-agreement-violation-dispute.html)). |
| Scraping WhoScored, Sofascore, Understat | No licence for automated collection was found (terms not verified as permitting it); not a dependency we can defend. |
| [SkillCorner open data](https://github.com/SkillCorner/opendata) — tracking | Future research (different league, different modules). |
| Fantasy Premier League API (current-season player stats) | **Not evaluated yet.** It has current player-level numbers, but its terms of use must be checked before it is used. |

## 8. Attribution
* Event data: **Data provided by StatsBomb** (StatsBomb Open Data, non-commercial use).
* Match results and odds: **football-data.co.uk**.
