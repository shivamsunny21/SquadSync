# ⚽ SquadSync

### A Tactical Intelligence and Decision Support Platform for Football Analytics

SquadSync is an AI/ML-driven football analytics platform designed to transform raw football data into measurable insights, tactical intelligence, and evidence-grounded decision support.

Rather than functioning as a traditional statistics dashboard, SquadSync aims to build an intelligence pipeline that progresses from raw football events to features, patterns, tactical interpretation, prediction, and eventually natural-language access through a football-specific AI assistant.

---

## 🎯 Project Goals

SquadSync aims to provide two complementary modes:

### 👥 Fan Mode

Designed to help fans, students, and analysts understand:

- Match statistics
- Player performance
- Shot patterns
- Passing structures
- Tactical patterns
- Why certain events or changes occurred during a match

### 🧑‍🏫 Team / Coach Mode

Designed to support deeper analytical workflows such as:

- Squad intelligence
- Player profiling
- Player similarity
- Opponent analysis
- Team-style analysis
- Tactical comparison
- Evidence-grounded decision support

---

## 🏗️ Proposed Architecture

```text
Football Data Sources
        ↓
Data Ingestion & Cleaning
        ↓
Canonical Football Data Model
        ↓
Feature Engineering
        ↓
Match / Player / Team Intelligence
        ↓
Tactical Intelligence
        ↓
Prediction / Decision Support
        ↓
Evidence & Explanation Layer
        ↓
Football-Specific AI Assistant
        ↓
┌────────────────┬─────────────────┐
│    Fan Mode    │ Team/Coach Mode │
└────────────────┴─────────────────┘
```

The AI assistant is intended to act as an orchestration and explanation layer over the underlying analytics rather than generating unsupported football intelligence itself.

---

## ✅ Current Progress

### Data Pipeline

- StatsBomb Open Data integration
- Competition and season retrieval
- Match retrieval
- Event-level football data loading

### Match Analytics

Current match-level analysis includes:

- Goals
- Shots
- Shots on target
- Expected Goals (xG)
- Passes
- Completed passes
- Pass accuracy
- Pressures
- Carries

### Player Analytics

Current player-level analysis includes:

- Passes
- Completed passes
- Pass accuracy
- Shots
- Goals
- xG
- Carries
- Pressures
- Duels
- Interceptions

### Shot Map

Football pitch visualization of:

- Shot locations
- Expected-goal values
- Goals
- Team-level shooting output

### Passing Network

Graph-based passing analysis including:

- Player average passing positions
- Passing connections
- Passing volume
- Strongest passing combinations
- Degree centrality
- Betweenness centrality
- Network density

### Tactical Summary

The system can currently convert passing-network metrics into basic evidence-grounded natural-language observations.

Example:

```text
The highest-volume passer completed 44 passes.

The strongest passing route involved 10 completed passes.

The player with the highest degree centrality showed broad
direct connectivity within the team's passing network.
```

These observations describe measurable network patterns rather than claiming complete tactical explanations.

---

## 🧬 Deep Learning & GNN Extension (new)

An integrated Streamlit dashboard — **SquadSync — Football Deep Learning Intelligence** — on top of four
modules. Full definitions, leakage controls and results: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

The table below is the original study on **Bayer Leverkusen 2023/24**; the Premier League replication
follows in the Phase 1b table.

| Module | Method (honest label) | Headline result on held-out data |
|---|---|---|
| 1a. Passing-link GCN *(baseline)* | 2-layer GCN, pure PyTorch, **within-match link completion** on 68 team-match graphs (other pairs of the same match are visible — not a pre-match forecast) | Strong-link AUC 0.862 ± 0.002 (ensemble 0.873); on par with a logistic-regression + topology baseline (0.866); message passing adds +0.007 over the same network without it |
| 1b. Role-aware compatibility *(research extension)* | Event-derived role profiles, directed multi-relational interaction graphs, **R-GCN**, explainable experimental score | **Within-team** evaluation: defensive co-involvement — explainable score 0.720, R-GCN 0.733, both beat the individual-volume baseline (0.636; CI excludes 0). Attacking — **no method beats individual volume** (R-GCN 0.630 vs 0.633); the pooled R-GCN 0.713 is inflated by team identity. Message passing adds nothing over a plain MLP |
| 2. Team chemistry | Graph theory (weighted centrality, efficiency, removal simulation) | Structural analysis — no predictive claim |
| 3. Expected goals | MLP (64-32, BCEWithLogitsLoss) and gradient boosting on pre-shot + freeze-frame features, 46k shots | Unseen Leverkusen season AUC: gradient boosting 0.786, MLP 0.775, logistic regression 0.767 — paired test: neither model reliably beats the logistic regression; StatsBomb reference 0.787 |
| 4. Formation intelligence | **Transparent rule-based ranking** (Hungarian role assignment, opponent rules, Monte-Carlo weight sensitivity) — not a trained network | Leverkusen squad → 3-4-3 family (their actual 3-4-2-1) — a **sanity check only**: role fit is built from minutes played in that formation, so this agreement is expected by construction |

Results reproduce within ±0.007 AUC across machines (not bit-for-bit). The audit corrections of
2026-12-06 are summarised in [`docs/CHANGES.md`](docs/CHANGES.md).

### Phase 1b (2026-12-06): full Premier League, new methods, new dashboard

| Addition | Status | Headline (held-out data) |
|---|---|---|
| **Replication on Premier League 2015/16** (all 380 matches, StatsBomb Open Data; same code, unchanged) | implemented and tested | Learned pair models now beat individual volume **on attack and defence** within teams (R-GCN 0.733 vs 0.708 attack, 0.774 vs 0.744 defence); message passing still adds nothing over the same MLP; the explainable score's defensive advantage does **not** replicate. GCN link completion 0.877 = MLP 0.877. xG on 9,817 unseen shots: GBM 0.795, MLP 0.790, logistic regression 0.790 (tied) |
| **Pair synergy** (credibility-shrunk observed ÷ expected joint involvement) | implemented and tested — negative result | Past synergy barely predicts future synergy (Spearman 0.06 PL, 0.02 Leverkusen): shown as a descriptive summary only |
| **Dixon-Coles match model** on football-data.co.uk results 2015/16–2026/27 (local only) | implemented and tested | 1,270 test matches: RPS 0.2007 vs base rate 0.2316 (reliably better) and bookmaker market 0.1967 (reliably worse — the market sees team news) |
| **Chemistry formula fixes** (centralisation normaliser, same-pairs removal efficiency) | implemented and tested | A perfect star now scores 100 %; removing a player can no longer "improve" the team |
| **Dashboard** — 9 pages, dataset switch (Premier League default), validated palette, CI verdicts; design refresh and answer-first v2 layout with a global focus team 2026-12-07 (see CHANGES) | implemented and tested | Overview · Player profile · Player compatibility (+ pair synergy) · Team chemistry · Formation engine · Team style comparison · Expected goals · Premier League 2026/27 · Replication study |

### Phase A (2026-12-14): four leagues, expected threat, scouting

Demo script and likely viva questions: [`docs/DEMO.md`](docs/DEMO.md).

| Addition | Status | Headline (held-out data) |
|---|---|---|
| **Four full 2015/16 leagues** — Premier League, La Liga, Serie A, Ligue 1 (StatsBomb Open Data): 1,517 matches, 5.3 M events, 2,176 players, with a reconciliation report | implemented and tested | 78 of 84 data checks pass; every failure explained (3 unreleased Ligue 1 fixtures, a StatsBomb lineup quirk); one real team-name bug found and fixed |
| **Expected threat (xT)** — 16 × 12 value-iteration grid, every completed open-play pass and carry valued | implemented and tested | Leave-one-league-out: as a *location* score xT does **not** beat distance to goal (AUC 0.728–0.748 vs 0.730–0.749, paired CI slightly negative); grids transfer between leagues (r ≥ 0.997); player xT per 90 is a stable trait (split-half ρ 0.81) |
| **Style fingerprints + look-alikes** across four leagues | implemented and tested | Re-identification autumn → spring among 1,198 players: top-1 39.2 % [36.3, 42.5], top-5 65.7 % (chance 0.08 %); volume alone 10.2 %. Players who changed league: median rank 9 of ~447 (small sample) |
| **Replace a player** — shortlist for a departing player across four leagues: player style similarity (validated) + team-style similarity (an explicit hypothesis; an exploratory check on 19 league movers is inconclusive: Spearman 0.15 [−0.36, 0.61]), percentile gaps, touch maps, CSV export | implemented and tested (team-style term: experimental) | e.g. Alexis Sánchez (Arsenal) → Neymar, Coutinho, Insigne, Pedro … |
| **Threat network** — xT of completed open-play passes per passer → receiver pair, 80 teams | implemented and tested (descriptive) | 1.02 M passes, 43,871 pairs; strongest: Insigne → Higuaín, Deeney → Ighalo, Messi → Suárez, Özil → Giroud |
| **Role classifier** — 8 outfield roles from the style fingerprint, players held out (GroupKFold) | implemented and tested | Accuracy 83.5 % vs location-only 81.5 % (+2.0 [0.0, 3.9], borderline) and majority 19.1 %; macro-F1 0.72 vs 0.63 (+0.081 [0.043, 0.114], reliably better). Wide / attacking midfielders are the hard roles |
| **Game state (score effects)** — threat share and xG by leading / level / trailing, within team and within match | implemented and tested (observational) | Same match, same opponent: a team that falls behind takes +12.8 points more of the threat [11.8, 13.7]; within team +10.7 [9.3, 12.1], 78 of 80 teams. xG per 90 depends on opponent strength and the minute — reported, not interpreted as causal |
| **Opposition report** — one page per team (80): season xG story, shot maps for / against by possession origin, game-state profile, threat network, key players, Markdown export | implemented and tested (descriptive) | League tables match the real 2015/16 tables (Leicester 81, Barcelona 91, Juventus 91; PSG 93 from 37 matches — 3 Ligue 1 fixtures unreleased) |
| **Expected points (xPts)** — Poisson-binomial over shot xG, 80 team-seasons, plus a first-half → second-half predictive test | implemented and tested | Points vs xPts r = 0.89; Leicester +14.8 above xPts. First-half xG difference predicts second-half points r = 0.685 vs points 0.625; gap +0.060 [-0.039, +0.165] — suggestive, not established |
| **Player universe** — t-SNE map of 1,366 fingerprints, coloured by role / league / xT | implemented and tested (descriptive) | Trustworthiness 0.985; recall@10 0.48 (chance 0.007); separates left- and right-sided centre-backs and full-backs |
| **Matchup** (Opposition report) — your attack vs their defence by possession origin, head to head with xG | implemented and tested (descriptive) | e.g. Arsenal vs Leicester: 2–5 and 2–1 wins, xG 3.28–1.60 and 2.75–1.10 |
| **Ball regains and set pieces** (Opposition report) — where a team wins the ball (proxy: first action of each open-play possession), corners/free kicks taken and faced with xG | implemented and tested (proxy, labelled) | regain height vs PPDA r = -0.45 [-0.62, -0.24] over 80 teams; 0.035 xG per corner on average |
| **Season replays** (Expected points) — each league replayed 10,000 times from its shots' xG; share of replays in which each team finished in each position | implemented and tested (descriptive) | Leicester won 9.3 % of replayed titles, Arsenal 44.2 %; mean simulated points = xPts within 0.22 |
| **Club seasons 2015–2027** — any club of the big five leagues, season by season: points, position, shot and shots-on-target share, finishing / save proxies, points vs the market; which numbers repeat (per league and pooled) | implemented and tested (football-data.co.uk, local only) | 1,052 complete club-seasons. The market beats the points table at predicting second-half points in every league (pooled gap +0.085 [+0.063, +0.109]); SoT share clearly only in the Premier League (+0.055 [+0.007, +0.106]), pooled +0.031 [+0.007, +0.055] |
| **Title race for the big five leagues** — Dixon-Coles ratings, rolling weekly forecast and 20,000-run season simulation for each league separately; relegation and play-off places per league; five-league comparison on *Model evaluation* | implemented and tested (football-data.co.uk, local only) | Beats the base rate and trails the bookmakers in all five leagues (e.g. La Liga RPS 0.1950 vs market 0.1889 vs base 0.2263, results through 2026-12-14; `docs/METHODOLOGY.md` §10.1) |
| **Title race over time** — every week of 2026/27 and of the finished 2023/24–2025/26 seasons replayed with only the results known at the time; title / top-4 / relegation chances per club; scored against the final tables and against a table-only ablation | implemented and tested (football-data.co.uk, local only) | 15 finished league-seasons: calibrated (clubs given ~80 % for the title won it 79 % of the time); ratings beat the table alone for top 4 (Brier 0.0536 vs 0.0676) and relegation (0.0504 vs 0.0595); title not distinguishable (`docs/METHODOLOGY.md` §10.2) |
| **Fan view and Learn page** — the app opens in a simpler Fan view (7 pages, plain-language Home for any club in the five leagues; every fan page reads key findings → one main chart → "More"; one *Players* page with a percentile pizza, look-alikes, replacements and the player map); Analyst view keeps all 20 pages. *Learn the numbers*: 24 terms with live validation sentences | implemented and tested (headless audit of every page in both views; browser check at desktop and 375 px) | — |
| **Match centre** — any of 1,517 matches: score vs xG, result probabilities from the shots, momentum, xG race, both teams' shots, top players by xT | implemented and tested (descriptive) | e.g. Leicester 2–5 Arsenal: xG 1.60–3.28, Arsenal win in 74 % of matches with these chances; Arsenal led for 64 playing minutes |
| **Team style map (League DNA)** — PCA of 17 team measures, 80 teams | implemented and tested (descriptive) | Main axis 53 % of variance; xT difference vs points r = 0.80 (correlation only) |
| **Dashboard** — new *Four leagues* section: Scout (with head-to-head and touch-zone maps) · Expected threat (with a match story: xT momentum and xG race for any of 1,517 matches) · League DNA, plus Data quality; four new Home cards | implemented and tested | Headless run of all 13 pages and 22 widget combinations; browser check at 1440 × 900; match goals reconcile with all 1,517 official scores |

Details: [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md) §8–§11, data terms: [`docs/DATA.md`](docs/DATA.md).

Key principles:

- **Similarity ≠ compatibility.** The existing cosine-similarity model answers "who plays like X";
  compatibility asks "whose role complements X".
- **Observed vs hypothetical.** Pair metrics measured over ≥ 90 shared minutes are shown separately
  from profile-only estimates for players who never played together.
- **No invented data.** Off-ball runs are not in event data; "runner" and "pressing" signals are
  labelled event-derived proxies. No live scores, fixtures or synthetic training data.
- **Leakage controls everywhere.** Chronological / match-grouped splits, held-out edges removed from
  message passing, training-only feature statistics; guarded by tests.

---

## 🧠 Planned AI / ML Components

The project roadmap includes:

- Player similarity modelling
- Player-role classification
- Team-style clustering
- Tactical pattern detection
- Match-outcome prediction
- Context-aware analysis
- Opponent intelligence
- Evidence-grounded decision support
- Football-specific AI assistant
- Retrieval-Augmented Generation (RAG) as an extension

Advanced research modules may include graph neural networks, near-real-time analysis, computer vision, and experimental reinforcement learning.

---

## 🛠️ Technology Stack

### Current

- Python
- Pandas
- NumPy
- StatsBomb Open Data
- statsbombpy
- Matplotlib
- mplsoccer
- NetworkX
- Scikit-learn
- PyTorch (CPU) — GCN, R-GCN, neural xG
- Streamlit + Plotly — dashboard
- SciPy — Hungarian assignment, statistics

### Planned

- FastAPI
- PostgreSQL
- React / Next.js
- LLM API integration
- Vector retrieval / RAG

---

## 📁 Project Structure

```text
SquadSync/
├── app/
│   ├── streamlit_app.py          # dashboard entry point
│   ├── data_access.py, ui.py
│   └── views/                    # overview, compatibility, chemistry, xg, formation
├── artifacts/                    # trained models, metrics.json, predictions (reproducible)
│   ├── gnn/t3, gnn/t1            # passing-link GCN (thresholds 3 and 1)
│   ├── compatibility/            # R-GCN + explainable score outputs
│   └── xg/                       # neural xG model + preprocessing config
├── data/
│   ├── raw/statsbomb/            # cached StatsBomb JSON (git-ignored)
│   └── processed/                # existing CSVs + new event / interaction tables
├── docs/                         # METHODOLOGY.md, DATA.md (data card), CHANGES.md
├── reports/figures/              # static training / evaluation figures
├── src/
│   ├── config.py                 # paths, seeds, competitions
│   ├── data/                     # load_data.py, build_player_dataset.py (existing)
│   │                             # statsbomb_open.py, event_tables.py, build_event_tables.py, validation.py,
│   │                             # football_data_uk.py (new)
│   ├── analytics/                # existing modules + team_chemistry.py (new)
│   ├── features/                 # build_player_features.py (existing), shot_features.py, interaction_features.py (new)
│   ├── models/
│   │   ├── player_similarity.py  # existing
│   │   ├── gnn/                  # GCN link prediction: graph_data, gcn, baselines, train_compatibility, inference
│   │   ├── compatibility/        # role-aware: data, score, rgcn, train_role_compat, bootstrap, stratified_eval
│   │   ├── xg/                   # xg_model, train_xg
│   │   └── formation/            # engine (rule-based)
│   └── viz/pitch.py              # Plotly pitch helpers
├── tests/test_core.py
├── run_pipeline.py
├── requirements.txt
└── README.md
```

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/shivamsunny21/SquadSync.git
cd SquadSync
```

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

Install dependencies (Python 3.11; on Windows the PyPI PyTorch wheel is CPU-only):

```bash
pip install -r requirements.txt
```

On Linux, install the CPU PyTorch build first to avoid the large CUDA download:

```bash
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
```

---

## ▶️ Running Current Modules

### Match Analysis

```bash
python src/analytics/match_analysis.py
```

### Player Analysis

```bash
python src/analytics/player_analysis.py
```

### Shot Map

```bash
python src/analytics/shot_map.py
```

### Passing Network

```bash
python src/analytics/passing_network.py
```

---

### Deep-learning extension — reproduce everything

The trained artifacts for both datasets are committed (`artifacts/`, about 26 MB). The dashboard also reads the processed tables (`data/processed/`, about 146 MB with both datasets), which are git-ignored: on a fresh clone, build them first with the data commands below (and in [`docs/DATA.md`](docs/DATA.md) §3). With tables and artifacts in place:

```bash
streamlit run app/streamlit_app.py
```

Retrain every model from the processed data (≈ 7–10 minutes on a 4-core CPU; headline metrics reproduce within ±0.007 AUC across machines, not bit-for-bit):

```bash
python run_pipeline.py --skip-data
```

Rebuild the data from StatsBomb Open Data too (downloads ~1,900 matches once, streamed, ~3 minutes on a fast connection; use `--xg-pool compact` for ~300 matches):

```bash
python run_pipeline.py
```

Individual steps:

```bash
python -m src.data.build_event_tables --xg-pool full
python -m src.features.interaction_features
python -m src.models.gnn.train_compatibility
python -m src.models.gnn.inference
python -m src.models.compatibility.train_role_compat
python -m src.models.compatibility.bootstrap
python -m src.models.compatibility.stratified_eval
python -m src.models.compatibility.synergy
python -m src.models.xg.train_xg
python -m src.features.actions          # four-league actions (Phase A)
python -m src.models.value.xt           # expected threat + player ratings
python -m src.models.scouting.fingerprint   # style fingerprints, re-ID test, team style
python -m src.models.scouting.roles   # role classifier, player-holdout CV
python -m src.features.match_timeline   # per-match momentum, shots and goals
python -m src.features.pair_threat      # passer -> receiver threat network
python -m src.features.game_state       # score effects (after match_timeline)
python -m src.models.value.expected_points   # xPts and the predictive test
python -m src.models.scouting.embedding     # player universe map
python -m src.features.regains              # ball-regain map and set-piece xG (Opposition report)
python -m src.models.value.season_sim       # 10,000 season replays from the shots' xG
python -m src.data.data_quality         # data-quality report
python -m pytest -q tests
```

The Phase A part in one command (after the four league datasets exist; `--dry-run` only prints the steps):

```powershell
python run_pipeline.py --four-leagues
```

Premier League 2015/16 (Windows PowerShell; build its tables first as in [`docs/DATA.md`](docs/DATA.md) §3, then retrain on it):

```powershell
$env:SQUADSYNC_DATASET = "epl_2015_16"
```

```powershell
python run_pipeline.py --skip-data
```

```powershell
Remove-Item Env:SQUADSYNC_DATASET
```

Current-season results and the match model (football-data.co.uk, kept local — not committed):

```powershell
python -m src.data.football_data_uk
```

Add La Liga, Serie A, Bundesliga and Ligue 1 for the Club seasons and title-race pages (same source and terms):

```powershell
python -m src.data.football_data_uk --all-leagues
```

```powershell
python -m src.models.match_outcome.dixon_coles --all-leagues
```

```powershell
python -m src.models.match_outcome.title_race_history --all-leagues
```

```powershell
python -m src.models.match_outcome.club_seasons
```

Dashboard (opens on the Premier League dataset; switch datasets in the sidebar):

```powershell
streamlit run app/streamlit_app.py
```

---

## 🗺️ Development Roadmap

```text
Data Foundation                ✅
Match Analytics                ✅
Player Analytics               ✅
Shot Analysis                  ✅
Passing Networks               ✅
Basic Tactical Summary         ✅

Multi-Match Player Dataset     ✅
Feature Engineering            ✅
Player Similarity              ✅
GNN Passing-Link Model         ✅  (baseline)
Role-Aware Compatibility       ✅  (experimental extension)
Team Chemistry Analysis        ✅
Neural xG                      ✅
Formation Intelligence         ✅  (rule-based)
Evaluation                     ✅  (held-out, CIs, baselines)
Web Interface (Streamlit)      ✅  (9 pages, two datasets)
Full-League Replication        ✅  (Premier League 2015/16)
Match Outcome Model            ✅  (Dixon-Coles, results data)
Player Role Classification     ⏳
Team Style Comparison          ✅  (descriptive)
Team Style Clustering          ⏳
Backend API                    ⏳
Football AI Assistant          ⏳  (will retrieve and explain these outputs)
```

---

## ⚠️ Project Status

SquadSync is currently under active development as an academic major project.

The current outputs should be interpreted as analytical prototypes rather than professional coaching recommendations. Advanced capabilities depend on the quality and availability of suitable football data.

---

## 👨‍💻 Contributors

- Suvrat Joshi
- Sushant Jaiswal
- Shivam Venkatesh

### Project Mentor

**Prof. Lalit Sachan**

School of Computer Science  
University of Petroleum & Energy Studies (UPES), Dehradun

---

## 📌 Data

The prototype uses **StatsBomb Open Data** for event-level football analytics (non-commercial licence, attribution: "Data provided by StatsBomb").

- Team intelligence (default): 1. Bundesliga 2023/24 — all 34 Bayer Leverkusen matches (both teams).
- Full-league event data (new, historical): Premier League 2015/16 — all 380 matches, 20 teams.
  Select it with `$env:SQUADSYNC_DATASET = "epl_2015_16"`; models are not yet retrained on it.
- Current-season results (new): football-data.co.uk, Premier League 2015/16 → 2026/27
  (`python -m src.data.football_data_uk`; kept local, not redistributed).
- Neural xG training pool: 1,865 matches from open men's competitions (see `src/config.py`).
- `data_manifest.json` in `data/processed/` records exactly what was built and when.
- Sources, terms, coverage, validation and limitations: [`docs/DATA.md`](docs/DATA.md).

Raw JSON is cached under `data/raw/` (git-ignored) and every table can be regenerated with `python run_pipeline.py`.

---

## 📄 License

A project license has not yet been selected.