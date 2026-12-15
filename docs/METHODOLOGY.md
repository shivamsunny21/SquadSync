# SquadSync — Deep Learning & GNN Extension: Methodology and Results

All numbers below are produced by the scripts in this repository on real StatsBomb Open Data
(seeds fixed, `src/config.py: SEED = 42`). Metric files live in `artifacts/*/metrics.json`.

**Reproducibility (corrected 2026-12-06).** An earlier version of this document claimed bit-for-bit
reproduction. An independent re-run of `python run_pipeline.py --skip-data` on a different machine
(same pinned package versions) reproduced every headline metric to within **±0.007 AUC** and
did not change any conclusion — but the numbers are **not bit-identical across machines**. Examples:
GCN t3 single-seed AUC 0.862 → 0.862, GCN t1 ensemble 0.809 → 0.816, R-GCN attack 0.713 → 0.715,
R-GCN defence 0.688 → 0.682, xG MLP external AUC 0.771 → 0.775. The values reported here are the
shipped artifacts in `artifacts/`.

**Audit notes (2026-12-06).** Sections 2, 3.5, 5, 6 and 7 were revised after an independent audit.
The main corrections: the GCN task is within-match link *completion*, not forecasting (§2); pooled
compatibility AUCs are inflated by team identity and must be read with the within-team results and
the individual-volume baseline (§3.5); the formation engine's agreement with Leverkusen's real
formation is a sanity check, not validation (§6).

**Phase 1b (2026-12-06).** New sections: replication of every module on the full Premier League
2015/16 (§8), pair synergy (§9), gradient-boosting xG (§5), two corrected chemistry formulas (§4), a
Dixon-Coles match model on results data (§10) and the redesigned dashboard (§11). The replication
**changes two earlier conclusions** (see §8.4): on 380 matches the learned compatibility models do
beat individual volume on attack, and the explainable score's defensive advantage does **not**
replicate.

---

## 1. Data sources

| Use | Data | Size |
|---|---|---|
| Team / player / network intelligence | StatsBomb Open Data, **1. Bundesliga 2023/24** (competition 9, season 281). StatsBomb released every **Bayer Leverkusen** match: 34 matches, both teams' events, lineups and shot freeze frames | 39,214 passes · 916 shots · 1,543 player-position stints · 68 team-match graphs |
| Neural xG training pool | StatsBomb Open Data men's competitions: Premier League, La Liga, Serie A, Ligue 1 2015/16 (full seasons), 1. Bundesliga 2015/16 (34 open matches), World Cup 2018 & 2022, Euro 2020 & 2024, Copa América 2024, AFCON 2023 | 1,865 matches · 46,350 shots |

* Licence: StatsBomb Open Data is free for non-commercial research with attribution.
* Current-season data for other clubs (e.g. Arsenal) is **not** openly available, so the
  dashboard focuses on Bayer Leverkusen 2023/24 and labels it as such.
* No synthetic data is used for training or evaluation. The interactive xG "model probe"
  queries the trained model with user-chosen inputs and is labelled as a probe.

### Pipeline (`src/data/`)
* `statsbomb_open.py` — cached raw-JSON client (`data/raw/statsbomb/`).
* `event_tables.py` — converts events to tables. Clock times are converted to **elapsed
  playing minutes** (StatsBomb restarts the clock at 45:00, so first-half stoppage time
  overlaps the second-half clock). Penalty shoot-outs (period 5) are excluded everywhere.
* Lineup repair (`clean_appearances`): a player substituted off / sent off cannot return.
  This fixes a real StatsBomb quirk (match 3895292, Vertessen: half-time substitution
  followed by a spurious "Player On" stint lasting to full time).
* `validation.py` — schema, range and label checks used by every loader.

---

## 2. Module 1a — GCN within-match passing-link completion (baseline)

**Task.** For two team-mates who shared ≥ 10 minutes on the pitch, predict whether they
form a *strong passing link* (≥ 3 completed passes between them in that match; 48 % positive).

**What kind of task this is (audit correction).** The message-passing graph is built from the
*other pairs' pass counts in the same match*. The model therefore fills in hidden links of a match
whose passing is otherwise already known — **graph completion, not pre-match prediction**. In real
use, anyone holding that match's passing data already knows every pair's count, so the task has no
direct deployment use; it is a representation-learning exercise. The only genuinely pre-match
baseline in the table below is *historical pair pass rate* (0.671). Preferential attachment, which
uses only each player's passing volume *within the same match*, already reaches 0.784.
Every candidate pair's count is observed, so **no negative sampling** is needed; a 0 means
"no strong link in that match", not "incompatible". Secondary target: ≥ 1 pass (78 % positive).

**Graphs.** 68 team-match graphs (both teams in all 34 matches). Edges = completed passes
between the pair (A→B + B→A), weight `log(1 + passes)`.

**Node features (19).** The existing per-90 profile (`player_similarity.FEATURES`, computed with
the existing `aggregate_players` / `add_per90_features`), profile-missing flag, nominal pitch
coordinates of the StatsBomb position, position-group one-hot, share of match played, starter flag.

**Model.** Two GCN layers `H' = Â H W` (`Â = D^-½(A+I)D^-½`), pure PyTorch, 64 → 32 dims;
symmetric MLP link head on `[h_u ⊙ h_v, |h_u − h_v|, shared-minutes share]`; `BCEWithLogitsLoss`.

**Leakage controls.**
1. Chronological split by match: 22 train / 6 validation / 6 test matches (44/12/12 graphs).
2. Node profiles use training matches only (leave-one-match-out for training graphs).
3. Training: each step, pairs are split 80/20; the loss uses only the 20 % that are **absent
   from message passing**.
4. Validation/test: 5-fold pair cross-fitting inside each unseen graph; the held-out fold is
   removed from `Â` (tested in `tests/test_core.py`).
5. Architecture variant chosen on **validation AUC only**: plain 0.793, + residual 0.853,
   **+ residual + degree features 0.863 (selected)**, + common-neighbour features 0.861.

**Results (test, 1,127 pairs, mean ± sd over 5 seeds).**

| Model | ROC-AUC | AP | Spearman vs passes |
|---|---|---|---|
| GCN (5-seed ensemble) | **0.873** | 0.869 | 0.730 |
| GCN (single seed) | 0.862 ± 0.002 | 0.858 | 0.712 |
| Same network, no message passing | 0.855 ± 0.005 | 0.851 | 0.700 |
| Logistic regression (pair + topology features) | 0.866 | 0.857 | 0.720 |
| Preferential attachment | 0.784 | 0.755 | 0.590 |
| Adamic–Adar | 0.739 | 0.706 | 0.460 |
| Historical pair pass rate | 0.671 | 0.685 | 0.346 |
| Feature cosine similarity | 0.625 | 0.581 | 0.242 |

≥ 1-pass target: GCN 0.799 ± 0.004, no-message-passing 0.799, logistic regression 0.792.

**Interpretation.** The plain GCN over-smooths on these small, dense graphs (density ≈ 0.8);
a residual skip and explicit degree features fix it. Message passing adds only +0.007 AUC over
the identical network without it (0.862 vs 0.855; on the ≥ 1-pass target, nothing), and a
well-engineered logistic regression is on par (0.866). **This model measures within-match passing
links, not football compatibility, and does not forecast future interactions**; it is kept as the
passing-frequency baseline and as a GNN learning exercise.

---

## 3. Module 1b — Role-aware compatibility (research extension)

Motivation: compatibility comes from **complementary roles** (e.g. a creator and a forward who
arrives in the box), not from pass volume. Similarity and compatibility are kept separate.

### 3.1 Event-derived features (`src/features/interaction_features.py`)
* **Player profiles (per 90):** progressive passes, through balls, key passes, xA (StatsBomb
  xG of assisted shots), carries, progressive carries, dribbles, shots, non-penalty xG,
  receptions in the final third / box, receptions of progressive passes / through balls,
  pressures, tackles, interceptions, blocks, recoveries, regain involvements, xG-chain.
* **Progressive action:** starts beyond the defending 40 yards and moves the ball ≥ 25 % closer
  to goal (and ≥ 5 yards), or enters the box from outside.
* **Role axes** (percentile within the reference pool): creation, progression, threat,
  **runner proxy**, retention, defending.
* **Directed pair interactions (u → v):** completed passes, progressive passes, chance-creating
  passes (key passes + through balls), final-third receptions, box receptions, xA.
* **Joint involvement (undirected):** xG of possessions ending in a shot in which *both* players
  had an on-ball action (pair xG-chain); defensive actions by both in an opponent possession
  that ends in an open-play regain.

**No movement data is invented.** "Runner proxy" = where the player *received* the ball
(through balls, progressive passes, box). "Pressing" = defensive event co-occurrence. Both are
labelled as event-derived proxies everywhere.

### 3.2 Relational GNN (`src/models/compatibility/rgcn.py`)
R-GCN with basis decomposition (3 bases), 12 relation types (5 directed types × in/out + 2 joint),
edge-aware decoder seeing both embeddings and the pair's own relation vector; two outputs
(attacking and defensive co-involvement).

### 3.3 Explainable experimental compatibility score (`src/models/compatibility/score.py`)
A supervised "compatibility" label does not exist, so the main output is a transparent score
with **weights fixed a priori** (balanced / chance-creation / defensive-solidity presets):

| Component | Definition |
|---|---|
| Role complementarity | 0.7 · max(√(supply_u · arrival_v), √(supply_v · arrival_u)) + 0.3 · (1 − role redundancy); supply = 0.6 creation + 0.4 progression, arrival = 0.5 runner proxy + 0.5 threat |
| Observed interaction | **only if ≥ 90 shared minutes**: percentiles of chance combos, progressive connections, advanced receptions, joint xG-chain, joint regains per 90 together; shrunk to 0.5 by reliability `m/(m+270)` |
| Attacking contribution | mean attacking profile of the pair |
| Defensive complementarity | 0.6 · max(D_u, D_v) + 0.4 · min(D_u, D_v) |
| Tactical context | zone linkage: proximity of average on-ball locations + staggered lines |

Pairs with < 90 shared minutes are **hypothetical**: the observed component is absent and the
remaining weights are renormalised. Pass frequency is reported but is not a component.

### 3.4 Evaluation — rolling pre-match forecast
For every target match, all inputs come from matches **strictly before** it. Targets (held-out
match only): pair xG-chain per 90 shared minutes (attack) and joint regains per 90 (defence);
binary labels = above the training-period median (0.40 and 0.99 per 90). Split by target date:
26 / 12 / 12 target graphs (1,524 / 787 / 759 pairs). 95 % CIs resample whole target graphs (2,000×).

| Method | Attack AUC [95 % CI] | Defence AUC [95 % CI] |
|---|---|---|
| Pass frequency | 0.662 [0.556, 0.754] | 0.589 [0.513, 0.665] |
| Cosine similarity | 0.628 [0.537, 0.707] | 0.613 [0.516, 0.698] |
| Pair history | 0.681 [0.526, 0.796] | 0.635 [0.565, 0.712] |
| Explainable score (objective-matched) | 0.666 [0.571, 0.756] | 0.671 [0.609, 0.745] |
| Explainable score (balanced) | 0.642 [0.554, 0.736] | **0.691 [0.633, 0.747]** |
| Logistic regression (same inputs) | 0.694 [0.565, 0.808] | **0.713 [0.660, 0.778]** |
| MLP, no message passing | 0.698 [0.548, 0.803] | 0.689 [0.609, 0.774] |
| **R-GCN** | **0.713 [0.569, 0.812]** | 0.688 [0.634, 0.756] |
| Individual volume (product of the two players' own rates) *(added 2026-12-06)* | 0.648 [0.508, 0.783] | 0.590 [0.476, 0.709] |

R-GCN on "hypothetical" pairs (< 90 min together in the reference matches): attack AUC 0.686 vs
pass frequency 0.597 and cosine 0.537. **Caveat (audit):** 84 % of opponent pairs but only 6 % of
Leverkusen pairs fall into this group, because each opponent has at most one earlier match. These
are mostly *opponent teammates with thin history*, not players who have never played together, so
this does **not** validate hypothetical (recruitment-style) compatibility.

**Original conclusions** (kept for the record; read together with §3.5, which revises the attack
conclusion).
* Defence: the explainable score beats pass frequency reliably (difference CI +0.043 … +0.160).
* Attack: the R-GCN has the best point estimate, but **no method is reliably better than pass
  frequency** on this small test set.
* Role complementarity alone is weak (attack AUC 0.576): useful for explanation, not prediction.

### 3.5 Within-team evaluation and the individual-volume baseline (added 2026-12-06)

`python -m src.models.compatibility.stratified_eval` → `artifacts/compatibility/stratified_metrics.json`.

**Why.** The 12 test graphs mix Leverkusen pairs (attack label 49 % positive) and opponent pairs
(29 % positive). A flag that only says "this is a Leverkusen pair" already scores **attack AUC
0.605** (defence 0.514), so pooled attack AUCs partly measure team identity. The fair comparison
ranks pairs *inside each target graph* (same team, same match) and averages the 12 per-graph AUCs;
95 % CIs resample graphs. The key baseline is **individual volume** — if a pair score cannot beat
"both players are often involved", it is not measuring how well they combine.

| Method | Attack within-team AUC [95 % CI] | Δ vs volume [95 % CI] | Defence within-team AUC [95 % CI] | Δ vs volume [95 % CI] |
|---|---|---|---|---|
| Pass frequency | 0.584 [0.497, 0.668] | −0.126 … +0.028 | 0.584 [0.532, 0.636] | −0.117 … +0.017 |
| Cosine similarity | 0.571 [0.496, 0.650] | −0.142 … +0.007 | 0.578 [0.504, 0.653] | −0.110 … −0.008 |
| Pair history | 0.630 [0.540, 0.713] | −0.070 … +0.054 | 0.664 [0.593, 0.734] | −0.014 … +0.077 |
| Explainable (objective-matched) | 0.609 [0.491, 0.716] | −0.119 … +0.066 | 0.709 [0.633, 0.785] | −0.003 … +0.171 |
| Explainable (balanced) | 0.653 [0.591, 0.722] | −0.043 … +0.092 | **0.720 [0.653, 0.791]** | **+0.006 … +0.176** |
| Logistic regression | 0.611 [0.492, 0.716] | −0.130 … +0.086 | **0.736 [0.671, 0.808]** | **+0.010 … +0.206** |
| MLP, no message passing | 0.584 [0.447, 0.691] | −0.149 … +0.039 | **0.750 [0.692, 0.811]** | **+0.039 … +0.208** |
| R-GCN | 0.630 [0.565, 0.693] | −0.075 … +0.066 | **0.733 [0.666, 0.799]** | **+0.028 … +0.183** |
| Individual volume | 0.633 [0.577, 0.691] | — | 0.636 [0.545, 0.728] | — |

**Revised conclusions.**
* **Attack: no method beats individual volume inside a team** (every Δ interval contains 0). The
  R-GCN's pooled lead (0.713) comes largely from separating Leverkusen pairs from opponent pairs.
  Joint chance involvement, as measured here, is mostly explained by how involved each player is.
* **Defence: a real signal beyond volume.** The explainable score, logistic regression, the MLP and
  the R-GCN all beat individual volume within teams (intervals exclude 0). This is the one
  compatibility result that survives the stricter test.
* **Message passing adds nothing measurable:** the MLP without message passing (0.750) is at least
  as good as the R-GCN (0.733) on defence, and both are tied on attack.
* Therefore the dashboard presents compatibility as an **explainable, partially validated
  experimental score** — never as ground truth — and the defensive component is the only part
  with evidence of predictive value beyond player involvement.

---

## 4. Module 2 — Team chemistry (`src/analytics/team_chemistry.py`)

Graph theory on weighted directed passing graphs, reusing the existing
`get_pass_connections`, `get_player_positions`, `calculate_network_metrics` and `short_name`.
Metrics: weighted degree, weighted betweenness (distance = 1/passes), unweighted betweenness,
PageRank, density, weighted density, weighted global efficiency, reciprocity, weighted clustering,
strength centralisation; strong / weak links by quantile and **underused links** (players within
18 yards on average — using all touches, not pass origins — with a weak link).
**Player removal** deletes the node and re-measures: a structural sensitivity analysis, not a
prediction. GNN outputs appear in a separate, labelled section (replacement candidates by role
similarity + compatibility with the remaining players; GCN expectations for observed links).

**Formula corrections (2026-12-06, Phase 1b; covered by `tests/test_core.py`).**
1. **Strength centralisation.** Every pass adds to two players' strength, so the most centralised
   possible network (a star: every pass to or from one hub) has Σ(max_s − s) = (n − 2)·max_s. The old
   normaliser (n − 1)·max_s capped a perfect star at (n − 2)/(n − 1) — 90 % for 11 players. The
   normaliser is now (n − 2)·max_s, so a star scores exactly 100 %.
2. **Keystone ranking / removal efficiency.** The old ranking compared the whole team's efficiency
   *before* with the smaller team's efficiency *after* removal. Removing a weakly connected player
   could then look like an *improvement*, only because a poorly linked pair left the average. Both
   sides are now averaged over the **same ordered pairs of remaining players**
   (`weighted_global_efficiency(G, among=remaining)` vs `weighted_global_efficiency(H)`), so the
   drop is never negative and measures how much the other players relied on the removed one. The
   dashboard labels it "Team-mates' passing efficiency".

---

## 5. Module 3 — Neural xG (`src/models/xg/`)

**Inputs (pre-shot only).** Distance, log distance, visible goal angle, lateral offset; body part,
technique, shot type, play pattern; first time, one-on-one, open goal, aerial won, follows dribble,
under pressure; assist type (cross, through ball, cut-back, high, set piece); freeze frame:
defenders and attackers in the shooting cone, goalkeeper in cone / distance to goal / to shooter,
nearest defender, defenders within 5 yards. StatsBomb xG is **never** an input.

**Model.** `Linear(64) → ReLU → Linear(32) → ReLU → Linear(1)` (logit), dropout 0.1,
`BCEWithLogitsLoss`, Adam, early stopping on validation log loss, 5 seeds. Penalties excluded
and assigned the training conversion rate (0.742).

**Splits.** GroupShuffleSplit by match: 32,193 train (1,305 matches) / 6,804 val / 6,830 test.
External test: 908 non-penalty shots from the Leverkusen 2023/24 matches (unseen season).

**Gradient boosting (added 2026-12-06).** `HistGradientBoostingClassifier` on the same inputs
(learning rate 0.05, 31 leaves, ≥ 40 shots per leaf, L2 1.0); the number of trees is chosen on
validation log loss (107 trees for this pool), then an isotonic calibration is fitted on the
validation shots. It is a strong tabular baseline, not a neural network.

**Paired comparison (added 2026-12-06).** Overlapping marginal CIs do not test a difference. Each
model is therefore also compared with the full-feature logistic regression on the *same* bootstrap
resamples of matches (1,000×); the interval is for (model AUC − logistic regression AUC).

| Model | Test AUC | Test log loss | Ext AUC [95 % CI by match] | Ext log loss | Ext ECE | Δ ext AUC vs LogReg-all (paired 95 % CI) |
|---|---|---|---|---|---|---|
| LogReg · distance + angle | 0.737 | 0.292 | 0.727 [0.668, 0.786] | 0.319 | 0.013 | −0.081 … −0.002 |
| LogReg · all features | 0.799 | 0.267 | 0.767 [0.706, 0.822] | 0.297 | 0.025 | — |
| Gradient boosting | **0.807** | **0.263** | **0.786 [0.730, 0.838]** | **0.289** | 0.018 | −0.002 … +0.038 |
| Gradient boosting · isotonic | 0.806 | 0.265 | 0.785 [0.731, 0.836] | 0.291 | 0.017 | −0.001 … +0.038 |
| Neural MLP | 0.799 | 0.266 | 0.775 [0.717, 0.829] | 0.296 | 0.021 | −0.009 … +0.024 |
| StatsBomb xG (reference) | 0.806 | 0.263 | 0.787 [0.727, 0.841] | 0.289 | 0.014 | −0.006 … +0.042 |

MLP across 5 seeds: test AUC 0.801 ± 0.002, external 0.769 ± 0.003. Top permutation importances:
goal angle, body part, nearest defender, defenders in the shooting cone, log distance.

**Why the MLP numbers changed (2026-12-06).** The artifacts were regenerated to add the gradient
boosting. The deployed MLP (seed with the lowest validation log loss, seed 45 both times) moved from
test 0.802 / external 0.771 (artifacts of 2026-11-26) to 0.799 / 0.775. This was investigated: a
re-run of the MLP alone with the gradient-boosting code removed gives the same per-seed results on
this machine (seed 42 external AUC 0.7704 in both), so adding the GBM did not cause the change. It is
the cross-machine / environment effect already reported at the top of this document (the earlier
re-run had also given test 0.799, external 0.775). Seed 43 reproduces to within 10⁻⁶ and seed 44
to within 10⁻⁴ (same stopping epoch); seeds 42, 45 and 46 stopped at different epochs. No
conclusion changes.
Note also that `one_on_one` and `open_goal` are StatsBomb annotator judgements made at the moment
of the shot — legitimate pre-shot inputs, but subjective labels rather than measurements.

**Interpretation:** on the paired test, neither the MLP nor the gradient boosting is reliably
better than the full-feature logistic regression (both intervals contain 0), while distance + angle
is reliably worse. Gradient boosting has the best point estimates of our models and essentially
matches StatsBomb's commercial model on this season, but 908 shots cannot separate them. The neural
network brings no measurable gain over a linear model with the same features. Freeze-frame features
carry real signal: defender position and cone occupancy rank among the top features. The Premier
League replication (§8.3) gives the same picture with ten times more shots.

---

## 6. Module 4 — Formation intelligence (`src/models/formation/engine.py`)

**Not a trained model.** Ranking = 40 % player-role fit + 25 % objective alignment + 20 % opponent
context + 15 % observed usage.
* Player-role fit: Hungarian assignment of the available squad (≥ 270 min) to 11 slots; fit =
  0.65 × experience (real StatsBomb position minutes × role compatibility × side) + 0.35 ×
  event-derived role profile.
* Objective alignment: structural properties derived from each template's slots (width, central
  control, rest defence, front press, box presence).
* Opponent context: rules on opponent indicators (pass share, PPDA, wide-attack share, counter
  shots, long-pass share, defensive height) as percentiles among the teams that faced the squad.
* Observed usage: minutes in the formation family (StatsBomb codes mapped, e.g. 3421 → 3-4-3) and
  xG for/against per 90 (descriptive).
* Uncertainty: 1,000 Dirichlet perturbations of the weights → score interval and P(ranked first);
  confidence also reflects natural-role coverage and observed minutes.

**Validity notes (audit 2026-12-06).**
* The engine ranks Leverkusen's squad into the 3-4-3 family, matching their real 3-4-2-1. This is a
  **sanity check, not validation**: player-role fit is built from the positions players logged
  *while playing that formation* (e.g. wing-back minutes exist because Leverkusen used wing-backs),
  and 15 % of the score is observed usage of that formation. The result is largely guaranteed by
  construction.
* Opponent percentiles are computed only from matches **against Leverkusen** (each opponent
  appears twice). Indicators such as pass share and defensive height are therefore biased by that
  single strong opponent and are not general team tendencies.
* There are no formation-outcome labels, so the ranking cannot be evaluated for correctness; it
  remains an explainable discussion aid.

---

## 7. Limitations
* 34 matches of one dominant team; opponents appear only against Leverkusen (two matches each).
* Event data has no off-ball movement; proxies are labelled.
* Removal scenarios are structural, not causal or predictive.
* Formation rankings encode expert rules; they support discussion, not outcome prediction.
* Small test sets → wide confidence intervals (reported).
* Pooled pair-level AUCs mix Leverkusen and opponent pairs, whose label rates differ (attack: 49 % vs
  29 % positive). Within-team results (§3.5) are the fairer comparison.
* "Hypothetical" pairs in the compatibility test are mostly opponent teammates with thin history,
  not players who have never played together; hypothetical (recruitment-style) compatibility is
  **not validated**.
* Metrics reproduce within ±0.007 AUC across machines, not bit-for-bit.
* (Phase 1b) The Premier League replication is one season from 2015/16 — eight years older than the
  Leverkusen season and played under different tactical norms. Agreement between the two datasets
  makes a finding more credible; disagreement cannot say whether league, era or the single-team
  sample is responsible.
* (Phase 1b) Pair synergy is descriptive: it does not persist from one period to the next (§9).
* (Phase 1b) The Dixon-Coles model uses scores only: no team news, injuries, transfers or xG. It is
  reliably worse than the betting market (§10) and is not a betting tool. Results data come from
  football-data.co.uk ("All Rights Reserved") and stay local; derived files are git-ignored.

---

## 8. Replication on the full Premier League 2015/16 (added 2026-12-06)

**Why.** Every module was first built on 34 matches of one dominant team, where opponents appear in
only two matches. StatsBomb Open Data also contains **every** match of the 2015/16 Premier League
(380 matches, both teams, freeze frames). The same code was re-run on it **unchanged** — same
features, same split rule (22 : 6 : 6 of the season by date), same label rule (above the training
median), same evaluation and bootstrap — selected with `SQUADSYNC_DATASET=epl_2015_16`
(`src/config.py: dataset_dirs`). Outputs: `artifacts/datasets/epl_2015_16/`. The dashboard's
*Replication study* page reads both sets of artifacts side by side.

| | Leverkusen 2023/24 | Premier League 2015/16 |
|---|---|---|
| Compatibility test graphs / pairs | 12 / 759 | 134 / 8,421 |
| GCN test graphs / pairs | 12 / 1,127 | 134 / 10,452 |
| xG unseen-season shots (non-penalty) | 908 | 9,817 |
| xG training pool | all other open competitions | the same pool **minus** Premier League 2015/16 |

### 8.1 GCN passing-link completion (§2)
≥ 3-pass target, test AUC: GCN 0.877, same network without message passing 0.877, logistic
regression on pair + topology features 0.866, 5-seed GCN ensemble 0.882, historical pair rate 0.699.
≥ 1-pass target: GCN 0.843 vs no message passing 0.844. **Replicates:** message passing adds nothing
measurable over the same network without it.

### 8.2 Compatibility, within-team (§3.5)
The team-identity shortcut disappears in a full league: a "which team is this pair from" flag
scores attack AUC 0.529 (Leverkusen: 0.605), defence 0.488.

| Method | Attack within-team AUC [95 % CI] | Δ vs volume | Defence within-team AUC [95 % CI] | Δ vs volume |
|---|---|---|---|---|
| Pass frequency | 0.636 [0.613, 0.659] | −0.099 … −0.046 | 0.670 [0.654, 0.686] | −0.090 … −0.056 |
| Cosine similarity | 0.549 [0.528, 0.569] | −0.192 … −0.125 | 0.562 [0.549, 0.577] | −0.206 … −0.157 |
| Pair history | 0.686 [0.661, 0.712] | −0.033 … −0.009 | 0.723 [0.703, 0.742] | −0.032 … −0.013 |
| Explainable (objective-matched) | 0.720 [0.695, 0.743] | −0.002 … +0.025 | 0.721 [0.700, 0.742] | −0.039 … −0.008 |
| Explainable (balanced) | 0.720 [0.695, 0.741] | −0.003 … +0.026 | 0.683 [0.662, 0.704] | −0.083 … −0.041 |
| Logistic regression | 0.731 [0.706, 0.754] | **+0.005 … +0.042** | 0.772 [0.751, 0.791] | **+0.014 … +0.042** |
| MLP, no message passing | **0.734 [0.707, 0.759]** | **+0.012 … +0.042** | **0.776 [0.756, 0.795]** | **+0.019 … +0.045** |
| R-GCN | 0.733 [0.706, 0.758] | **+0.009 … +0.041** | 0.774 [0.754, 0.793] | **+0.017 … +0.043** |
| Individual volume | 0.708 [0.680, 0.734] | — | 0.744 [0.723, 0.766] | — |

### 8.3 Expected goals (§5)
Evaluated on all 9,817 non-penalty Premier League 2015/16 shots; that competition is removed from
the training pool (GBM: 81 trees).

| Model | Test AUC | Ext AUC [95 % CI by match] | Ext log loss | Ext ECE | Δ ext AUC vs LogReg-all (paired) |
|---|---|---|---|---|---|
| LogReg · distance + angle | 0.755 | 0.735 [0.719, 0.751] | 0.279 | 0.008 | −0.067 … −0.043 |
| LogReg · all features | 0.815 | 0.790 [0.774, 0.805] | 0.256 | 0.006 | — |
| Gradient boosting | 0.809 | 0.795 [0.780, 0.809] | 0.255 | 0.009 | −0.002 … +0.012 |
| Gradient boosting · isotonic | 0.807 | 0.792 [0.777, 0.807] | 0.261 | 0.012 | −0.005 … +0.010 |
| Neural MLP | 0.813 | 0.790 [0.775, 0.805] | 0.258 | 0.012 | −0.004 … +0.006 |
| StatsBomb xG (reference) | 0.814 | 0.795 [0.780, 0.811] | 0.253 | 0.003 | −0.002 … +0.014 |

MLP across 5 seeds: test 0.812 ± 0.001, external 0.790 ± 0.001. Note the gradient boosting is
slightly *below* the logistic regression on the held-out pool matches (0.809 vs 0.815) but slightly
above it on the unseen season; neither difference is reliable.

### 8.4 What replicates and what does not

| Claim | Leverkusen | Premier League | Replicates? |
|---|---|---|---|
| Message passing adds no measurable gain over the same network (GCN and R-GCN) | yes | yes | ✓ |
| xG: neural MLP vs logistic regression (paired) | tied | tied | ✓ |
| xG: gradient boosting vs logistic regression (paired) | tied | tied | ✓ |
| R-GCN beats individual volume within team · defence | better | better | ✓ |
| R-GCN beats individual volume within team · attack | tied | **better** | ✗ |
| Explainable defensive score vs individual volume (within team) | tied (balanced preset: better) | **worse** | ✗ |
| Pooled attack AUC inflated by team identity (> 0.55) | 0.605 | 0.529 | ✗ |
| Pair synergy is not a stable trait (§9) | ρ 0.02 | ρ 0.06 | ✓ |

**Revised conclusions.**
* With ten times more test graphs, the **learned pair models (logistic regression, MLP, R-GCN) beat
  individual volume on both attack and defence**. The Leverkusen "attack: nothing beats volume"
  result was a small-sample outcome. The gains are modest (+0.01 … +0.04 AUC).
* The R-GCN is **not** better than the identical network without message passing on either
  dataset. The useful signal is in the pair features, not in graph propagation.
* The **explainable score does not keep its defensive advantage**: on the Premier League it is
  reliably *worse* than individual volume on defence and only tied on attack. It stays useful as a
  transparent explanation of *why* a pair might fit, not as the best predictor.
* The team-identity shortcut was a feature of the single-team release, not of the method.

---

## 9. Pair synergy (added 2026-12-06; `src/models/compatibility/synergy.py`)

**Question.** Two busy players are involved in many of the same chances simply because each is
involved in many chances. Does a pair combine **more than their individual involvement predicts**?

**Definition** (per pair, from matches before the target match only):
* r_u, r_v — each player's own rate per 90 (xG-chain for attack, regain involvements for defence),
  from the same event-derived profiles used everywhere else.
* Expected joint rate under independence: E = c_team · r_u · r_v, where c_team is fitted on the
  team's own earlier pairs so that Σ observed = Σ expected.
* Observed joint rate J per 90 shared minutes; m = shared minutes.
* Credibility (empirical-Bayes style) shrinkage: R = (J·m + E·k)/(m + k), prior strength
  k = 270 minutes (three matches; k = 90 and 810 reported as sensitivity checks).
* Synergy S = R / E (1 = exactly as expected). The "volume × synergy" predictor is E·S = R.

**Tests.** (1) Rolling forecast within each team, as in §3.5. (2) **Persistence:** Spearman
correlation between a pair's synergy in earlier matches and in the target match, for pairs with
≥ 270 shared minutes of history (95 % CI by bootstrap).

| Method (within-team AUC; Δ vs individual volume) | Leverkusen attack | Leverkusen defence | Premier League attack | Premier League defence |
|---|---|---|---|---|
| Individual volume (baseline) | 0.633 | 0.636 | 0.708 | 0.744 |
| Pair history | 0.630 (−0.070 … +0.054) | 0.664 (−0.014 … +0.074) | 0.686 (−0.033 … −0.009) | 0.723 (−0.030 … −0.012) |
| Volume × synergy (k = 270) | 0.661 (−0.022 … +0.082) | 0.671 (+0.001 … +0.077) | 0.702 (−0.014 … +0.002) | 0.738 (−0.012 … +0.000) |
| Synergy lift alone | 0.429 (−0.326 … −0.086) | 0.525 (−0.299 … +0.105) | 0.462 (−0.285 … −0.206) | 0.492 (−0.280 … −0.225) |
| Volume × synergy (k = 90) | 0.664 (−0.020 … +0.084) | 0.671 (−0.001 … +0.078) | 0.697 (−0.020 … −0.002) | 0.734 (−0.018 … −0.003) |
| Volume × synergy (k = 810) | 0.659 (−0.022 … +0.079) | 0.673 (+0.005 … +0.078) | 0.706 (−0.007 … +0.003) | 0.743 (−0.006 … +0.003) |

Persistence (Spearman, past vs future synergy): Leverkusen attack 0.023 [−0.130, 0.177], defence
−0.058 [−0.127, 0.032] (330 pairs); Premier League attack 0.064 [0.035, 0.095], defence −0.015
[−0.038, 0.011] (≈ 6,900 pairs).

**Conclusion — a negative result, reported as such.** Synergy alone ranks pairs *worse than chance*
on later matches, and adding it to volume does not help on the Premier League (the one "better" on
Leverkusen defence has a lower bound of +0.001 and does not replicate). Past synergy barely predicts
future synergy (ρ ≤ 0.06). Pair synergy is therefore shown in the dashboard as a **descriptive
season summary** with this warning, never as a stable partnership trait.

---

## 10. Match model: Dixon-Coles (added 2026-12-06; `src/models/match_outcome/dixon_coles.py`)

**Data.** Results and average pre-match odds for every Premier League match from 2015/16 to
2026-12-14 (4,330 matches; football-data.co.uk, local use only, see `docs/DATA.md`). This is
current-season data; it contains scores, not events. (Numbers in this section refreshed on
2026-12-15 from the artifacts rebuilt after the latest download; the other four leagues follow in
§10.1, the week-by-week title race in §10.2.)

**Model.** Home goals ~ Poisson(λ), away goals ~ Poisson(μ) with
log λ = base + home + att_home − def_away and log μ = base + att_away − def_home, plus the
Dixon-Coles τ correction for the four low scores (0-0, 1-0, 0-1, 1-1) with parameter
ρ ∈ [−0.2, 0.2]. A shared pair of "promoted side" offsets (attack, defence) is added for every team
in its first season back in the league, so a newly promoted team starts as a typical promoted side
rather than at league average. Estimation maximises a time-weighted log-likelihood (weight
exp(−ξ·days), ξ = ln 2 / half-life) with a ridge penalty λ_r·Σ(att² + def²). L-BFGS-B with an
analytic gradient (checked against finite differences in `tests/test_core.py`); every fit
converged.

**Protocol (no look-ahead).** Before every calendar week the model is refitted on the previous
three years of matches only, then predicts that week. Half-life ∈ {120, 240, 365, 730} days and
ridge ∈ {1, 3, 10, 30} were chosen on the 2020/21–2022/23 seasons (RPS) → **half-life 240 days,
ridge 3** (validation RPS 0.2077). Test seasons: 2023/24, 2024/25, 2025/26 and the 2026/27 season so
far — 1,290 matches never used for any choice.

**Scores.** Ranked probability score (RPS, the standard for ordered H/D/A outcomes), log loss,
Brier, accuracy. Differences are paired, with 95 % CIs from a bootstrap over matches.

| Model (test, 1,290 matches) | RPS | Log loss | Brier | Accuracy | Δ RPS vs Dixon-Coles (95 % CI) |
|---|---|---|---|---|---|
| Dixon-Coles | 0.2004 | 0.984 | 0.587 | 51.6 % | — |
| Independent Poisson (ρ = 0 ablation) | 0.2005 | 0.986 | 0.588 | 51.6 % | −0.0001 … +0.0003 (tied) |
| Base rate (H/D/A frequencies) | 0.2313 | 1.075 | 0.651 | 43.0 % | +0.0245 … +0.0378 (worse) |
| Bookmaker market (average odds, overround removed) | **0.1970** | **0.974** | **0.580** | **53.3 %** | −0.0066 … −0.0002 (better) |

Per test season, Dixon-Coles RPS: 0.1913 (2023/24), 0.1977 (2024/25), 0.2101 (2025/26),
0.2060 (2026/27, 150 matches). Mean fitted ρ = −0.026; mean home advantage = 0.175 on the log
scale (home expected goals × 1.19).

**Interpretation.** The model is clearly better than base rates and clearly worse than the market,
as expected: bookmakers see team news, injuries and transfers; this model sees only scores. The
τ correction does not change H/D/A probabilities measurably here (ρ ≈ 0). The model's value is as
a transparent, reproducible baseline for "current strength", not as a predictor that beats the
market.

**Season projection (2026/27).** Ratings frozen at the last data date; the 230 remaining fixtures of
the double round-robin (dates unknown) are simulated 20,000 times; ties after points, goal
difference and goals scored are broken at random (head-to-head not modelled). Outputs: expected
points with 10th–90th percentiles, expected position, P(title), P(top 4), P(relegation). These are
model outputs conditional on the stated assumptions, not forecasts with team news.

### 10.1 The other four leagues (added 2026-12-15)

`python -m src.models.match_outcome.dixon_coles --all-leagues` runs exactly the same code, grid and
protocol on La Liga, Serie A, the Bundesliga and Ligue 1 (football-data.co.uk, results through
2026-12-13/14, local use only). Each league is tuned on its own 2020/21–2022/23 matches and tested
week by week on its own 2023/24 → 2026/27 matches; nothing is shared between leagues. Outputs go to
`artifacts/match_outcome/{league}/` (the Premier League keeps `artifacts/match_outcome/`). Re-running
the Premier League with the new code reproduced every earlier Premier League artifact exactly (same
seed and data; the only change is a new `p_playoff` column, all zero there).

| League | Half-life, ridge | Test matches | Dixon-Coles RPS | Market RPS, Δ vs DC (95 % CI) | Base-rate RPS, Δ vs DC (95 % CI) | ρ = 0 ablation, Δ | Home goals × |
|---|---|---|---|---|---|---|---|
| Premier League | 240 d, 3 | 1,290 | 0.2004 | 0.1970, −0.0066 … −0.0002 | 0.2313, +0.0245 … +0.0378 | −0.0001 … +0.0003 | 1.19 |
| La Liga | 730 d, 3 | 1,302 | 0.1950 | 0.1889, −0.0086 … −0.0036 | 0.2263, +0.0252 … +0.0376 | −0.0001 … +0.0001 | 1.31 |
| Serie A | 240 d, 1 | 1,290 | 0.1950 | 0.1889, −0.0089 … −0.0035 | 0.2299, +0.0278 … +0.0417 | −0.0001 … +0.0003 | 1.16 |
| Bundesliga | 365 d, 10 | 1,035 | 0.2038 | 0.1942, −0.0128 … −0.0063 | 0.2321, +0.0217 … +0.0349 | −0.0002 … +0.0005 | 1.25 |
| Ligue 1 | 240 d, 3 | 1,044 | 0.2114 | 0.2038, −0.0107 … −0.0048 | 0.2332, +0.0145 … +0.0287 | −0.0004 … +0.0001 | 1.20 |

The Premier League result replicates in every league: the model is reliably better than base rates,
reliably worse than the bookmakers, and the ρ correction is indistinguishable from zero for H/D/A
probabilities. Every fit converged. No test match lacked odds (the one Serie A match without odds,
2021/22, falls in a validation season, where odds are not used; the code would drop such a match
from every model's score). Differences in RPS between leagues mostly reflect how lopsided the
matches are, not the model: compare the market column, which is lowest in Serie A and highest in
Ligue 1.

**League formats in the simulation** (current season, checked against the data: in every completed
season the clubs that left the league next season were exactly these places, except where a play-off
or head-to-head decided):

| League | Clubs | Relegated directly | Relegation play-off | Ties after points |
|---|---|---|---|---|
| Premier League, La Liga, Serie A | 20 | bottom 3 | — | goal difference, goals scored, random |
| Bundesliga, Ligue 1 | 18 | bottom 2 | 16th (result not simulated; `p_playoff` = chance of finishing there) | goal difference, goals scored, random |

La Liga and Serie A break ties on head-to-head records first, which is not modelled. The data show
why that matters: La Liga 2025/26 ended with three clubs on 42 points, goal difference puts Levante
18th, but the club that left the league was Mallorca (17th on goal difference). "Top 4" is reported
as a position band, not as a claim about European places (those depend on cups and UEFA coefficients).
Points deductions are not modelled.

**2026/27 so far** (results through 2026-12-13/14; ratings frozen at the last data date, 20,000 simulations
per league; these figures change with every download):

| League | Played / remaining | Leader now | Title favourite in the simulation | Highest relegation probability |
|---|---|---|---|---|
| Premier League | 150 / 230 | Arsenal, 34 pts | Arsenal 82.4 % (Manchester City 10.4 %) | Ipswich Town 90.7 % |
| La Liga | 162 / 218 | Barcelona, 48 pts | Barcelona 94.4 % (Real Madrid 5.5 %) | Malaga 99.9 % (5 pts from 16) |
| Serie A | 150 / 230 | Lazio, 39 pts | Inter Milan 45.5 % (Roma 27.5 %) | Venezia 73.2 % |
| Bundesliga | 117 / 189 | Borussia Dortmund, 30 pts | Bayern Munich 65.8 % (Dortmund 20.3 %) | Union Berlin 70.8 % |
| Ligue 1 | 126 / 180 | Paris Saint-Germain, 35 pts | Paris Saint-Germain 98.2 % (Marseille 1.2 %) | Le Havre 74.3 % |

In Serie A and the Bundesliga the simulation's favourite is not the current leader: the ratings
weight three years of results (half-life 240 and 365 days), so a strong side a few points behind is
favoured over a leader with a weaker record. That is the model's assumption, stated, not a
forecast with team news.

### 10.2 Title race over time, and were the odds any good? (added 2026-12-15; `src/models/match_outcome/title_race_history.py`)

`python -m src.models.match_outcome.title_race_history --all-leagues` (about 1.5 minutes) replays the
title race week by week. Before every calendar week (Monday) of the 2026/27 season and of the three
finished test seasons 2023/24–2025/26, it uses **only the matches played before that Monday**:
refit Dixon-Coles (the league's half-life and ridge, chosen on 2020/21–2022/23, i.e. before every
replayed season), take the table at that moment, and simulate the rest of the double round-robin
4,000 times. The last point of the current season uses the same fit and 20,000 runs as the main
page and is asserted to reproduce `season_simulation.csv` exactly. All weekly refits converged.

**Ablation: the table alone.** The same simulation with every club rated equal (attack = defence = 0,
no promoted offsets; fitted base rate and home advantage kept). It answers "what do points already won,
plus the fixtures left, say?"; the difference to the model is what the ratings add.

**Scoring.** For the 15 finished league-seasons (532 weekly snapshots), Brier score of P(title),
P(top 4) and P(relegated directly) for every club and week against the final table (points, goal
difference, goals). The interval of the model − table-only difference resamples whole league-seasons
(2,000 times), because the weeks of one season are strongly linked.

| Event | Brier, model | Brier, table only | Δ (95 % CI) | League-seasons model better |
|---|---|---|---|---|
| Title | 0.0151 | 0.0215 | −0.0126 … +0.0013 (not distinguishable) | 12 / 15 |
| Top 4 | 0.0536 | 0.0676 | −0.0218 … −0.0065 (model better) | 11 / 15 |
| Relegation (direct) | 0.0504 | 0.0595 | −0.0170 … −0.0006 (model better) | 13 / 15 |

**Calibration (all club-weeks, title).** Clubs given 70–90 % (mean 80 %) won the title 79 % of the
time (168 club-weeks); 30–50 % (mean 40 %) → 46 % (136); 10–30 % (mean 17 %) → 15 % (324). Top 4 and
relegation are similarly close to the diagonal, with the 70–98 % bins slightly over-confident
(e.g. top 4: predicted 80 %, happened 74 %). Club-weeks are not independent, so these are
descriptions, not tests.

**By league** the picture is mixed, as expected from three seasons each: the ratings help most in La
Liga (top 4) and the Premier League and Ligue 1 (title, relegation); in Serie A the table alone was as
good or better (title 0.0242 vs 0.0249, relegation 0.0798 vs 0.0934), and in the Bundesliga the title
scores are equal (0.0160 vs 0.0162).

**How early was each champion seen?** Pre-season title chance and the week from which the champion
stayed the favourite (replayed with that week's information only):

| League | 2023/24 | 2024/25 | 2025/26 |
|---|---|---|---|
| Premier League | Manchester City 80 %, from 15 Apr 2024 | Liverpool 7 %, from 18 Nov 2024 | Arsenal 35 %, from 29 Sep 2025 |
| La Liga | Real Madrid 36 %, from 2 Oct 2023 | Barcelona 21 %, from 17 Feb 2025 | Barcelona 49 %, from 24 Nov 2025 |
| Serie A | Inter Milan 25 %, from 11 Sep 2023 | Napoli 1 %, from 28 Apr 2025 | Inter Milan 56 %, from 18 Aug 2025 |
| Bundesliga | Bayer Leverkusen 2 %, from 12 Feb 2024 | Bayern Munich 39 %, from 19 Aug 2024 | Bayern Munich 71 %, from 18 Aug 2025 |
| Ligue 1 | Paris Saint-Germain 48 %, from 7 Aug 2023 | Paris Saint-Germain 70 %, from 12 Aug 2024 | Paris Saint-Germain 77 %, from 11 Aug 2025 |

Napoli 2024/25 (1 % before the season, after 53 points and ninth place in 2023/24 by this table) and
Leverkusen 2023/24 (2 %, sixth the year before) are the clearest cases of what a results-only model cannot
see in August: changes of coach or squad show up only once the results do.

**Dashboard.** *Title race over time* tab on the title-race page: league and season pills, chance of
title / top 4 / relegation, one line per club that reached 5 % (the highlighted club always drawn),
hover for the table at that moment; key findings (biggest rise and fall, favourite since); the
calibration sentence for fans; for analysts, the table above, Brier by league, a reliability chart
and the champion table.

---

## 11. Dashboard (redesigned 2026-12-06; `app/`)

`streamlit run app/streamlit_app.py`. A sidebar selector switches the event dataset
(Premier League 2015/16 by default, or Leverkusen 2023/24); the event-data pages read that
dataset's artifacts, the Premier League 2026/27 page uses results data only, and the Replication page
reads both datasets. Pages: Overview · Player profile · Player compatibility (incl. pair synergy) · Team
chemistry · Formation engine · Team style comparison · Expected goals · Premier League 2026/27 ·
Replication study. Design rules: one validated colour palette (fixed categorical order, sequential
blue, red–grey–blue diverging, status colours reserved), every model result shown with its 95 % CI
and a verdict computed from the paired interval ("reliably better / not distinguishable / reliably
worse"), every proxy and limitation labelled on the page where it is used. Pages that need a
missing artifact say which script builds it instead of failing. Verified with headless
`streamlit.testing` runs of every page on both datasets (all widgets exercised, no exceptions) and
a visual check in a browser.

## 12. Four leagues, expected threat and style fingerprints (Phase A, added 2026-12-14)

### 12.1 Data
StatsBomb Open Data 2015/16 full seasons of the Premier League (380 matches), La Liga (380), Serie A
(380) and Ligue 1 (377 of 380 released): 1,517 matches, 5,321,459 events, 2,176 players, built with
the unchanged pipeline (`SQUADSYNC_DATASET=<key> python -m src.data.build_event_tables`, then the
interaction features). `src/data/data_quality.py` reconciles each league against independent records
(event goals vs the official score, matches listed vs downloaded vs processed, double round-robin
completeness, ≤ 11 players on the pitch, one spelling per player ID, xG range, …): **78 of 84 checks
pass**; the 6 failures are explained in `docs/DATA_QUALITY.md` (3 unreleased Ligue 1 fixtures, and a
StatsBomb lineup quirk where an injured player "returns" at the minute his substitute enters). The
check found and fixed one real bug: StatsBomb spells two Ligue 1 clubs differently in the events than
in the match file, so team names are now unified by team ID (`statsbomb_open.canonical_team_names`).

### 12.2 Expected threat (`src/features/actions.py`, `src/models/value/xt.py`)
Singh's (2018) expected threat on a 16 × 12 grid: for each zone, the share of open-play actions that
are shots (s) or moves (m), the mean StatsBomb xG of shots from the zone (g) and the transition matrix
of completed moves (T); xT = s·g + m·T·xT, solved by value iteration. A completed open-play pass or
carry is worth xT(end) − xT(start); failed moves score 0 (a known simplification). Set pieces and
penalties are excluded. 2,636,897 actions, 1,614,608 valued moves.

Validation (200 bootstrap resamples, seed 42):
* **Leave one league out.** xT fitted on three leagues scores one random action per possession of the
  fourth; target = the possession ends in a shot. AUC 0.738 / 0.748 / 0.732 / 0.728 (ENG / ESP / ITA /
  FRA) vs distance to goal 0.740 / 0.749 / 0.734 / 0.730. The paired difference is slightly *negative*
  in all four leagues (CI e.g. ENG [−0.0026, −0.0013]): **as a location score xT does not beat distance
  to goal**; for "ends in a goal" the two are tied in three leagues and xT is marginally worse in Ligue 1.
  The model's use is valuing *moves* (start → end), not ranking locations.
* **Transfer between leagues.** Grids fitted separately per league correlate at r = 0.997–0.999, so one
  pooled grid is used.
* **Player reliability.** Split-half (alternate appearances, ≥ 450 minutes in each half, 1,322
  players): Spearman ρ for xT added per 90 = 0.81 [0.79, 0.83] (Spearman–Brown full season 0.90);
  positive xT per 90 0.87; progressive actions 0.87; npxG 0.84; passes and carries per 90 0.93.

Player ratings (`player_ratings.csv`, 2,214 player-leagues, 1,366 with ≥ 900 minutes) give per-90 xT
from passes and carries, npxG, xA, progressive passes and carries, box entries and defensive actions,
with percentiles inside the coarse position group across all four leagues.

### 12.3 Style fingerprints and the re-identification test (`src/models/scouting/fingerprint.py`)
A fingerprint has three equally weighted groups of standardised features: **volume** (10 per-90
counts), **where** (share of actions in 24 pitch zones, mean touch position, mean height of defensive
actions) and **style** (pass length, forward / long / progressive pass share, completion, carry length
and progression, dribbles, key passes, through balls, box and progressive receptions, xT, npxG, xA per
90). Similarity is cosine similarity.

Before it is used for "players like X" it is tested: each player's fingerprint from matches before
1 January 2016 is ranked against every player's fingerprint from matches after it (≥ 600 minutes in
each half; 898 players queried against 1,198 candidates in all four leagues; 500 bootstrap resamples
over players).

| Features | Top-1 | Top-5 | Median rank | Chance top-1 |
|---|---|---|---|---|
| Volume only | 10.2 % [8.5, 12.4] | 27.2 % | 19 | 0.08 % |
| Where on the pitch | 14.4 % [12.1, 16.8] | 33.5 % | 14 | 0.08 % |
| **Full fingerprint** | **39.2 % [36.3, 42.5]** | **65.7 %** | **2** | 0.08 % |
| Full, same position group only (~358 candidates) | 40.9 % [37.4, 44.2] | 67.7 % | 2 | 0.28 % |

A player's style is far more recognisable than his workload. 19 players who changed league in
January give a small cross-league check: median rank 9 of ~447 (top-5 16 %, CI [0, 37]) — better than
chance but much weaker than within a league, as expected when team and league context change.
Caveat: most players stay in the same team across the two halves, so part of what makes a fingerprint
recognisable is the team's system; the test shows the fingerprint is stable, not that it is free of
team context.

**Role classifier** (`src/models/scouting/roles.py`): can the role be read from the fingerprint alone?
Label = the position a player played most minutes in (8 outfield roles, wing-backs merged into full-backs;
1,265 player-seasons). 5-fold GroupKFold by player, so every prediction comes from a model that never saw
the player; 500 bootstrap resamples of players.

| Model | Accuracy | Macro-F1 | Log loss |
|---|---|---|---|
| Majority class | 19.1 % | 0.06 | 1.96 |
| Location only (touch height, width, defensive height; logistic) | 81.5 % | 0.63 | 0.51 |
| **Fingerprint, logistic regression** | **83.5 %** | **0.72** | **0.40** |
| Fingerprint, gradient boosting | 83.1 % | 0.70 | 0.57 |

Most of a role is *where* a player is: location alone gets 81.5 %. The fingerprint adds reliably on the
smaller roles (macro-F1 +0.081, 95 % CI [0.043, 0.114]); the accuracy gain is borderline (+2.0 points
[0.0, 3.9]). Centre-backs, full-backs and strikers are near-perfect (F1 0.93–0.98); wide midfielders
(0.26), attacking midfielders (0.43) and central midfielders (0.56) are the hard ones — they share
zones with neighbouring roles. The dashboard shows each player's out-of-fold role probabilities.

Team style (`team_style.csv`): 17 season-average team measures (possession, pass accuracy, long-pass
share, crosses, through balls, final-third passes, wide share, high-press share, defensive line height,
PPDA proxy, shots, xG for and against, counter-attack shots, set-piece xG, xT created and conceded),
standardised over the 80 teams, PCA to two components (53 % and 12 % of the variance) and the three
nearest teams by cosine similarity.

### 12.4 Dashboard
New section *Four leagues · 2015/16*, independent of the event-dataset switch: **Scout** (threat vs
end-product map of every player, percentile bars, the player's 30 highest-xT actions on a pitch,
look-alikes with an "only other leagues" switch, a head-to-head with any player of the same position
group — radar, biggest percentile gaps and side-by-side 20 × 20-yard touch-zone maps with their overlap —
and the re-identification evidence), **Expected threat** (xT surface per league, the focus team's zones vs its league average,
80-team created vs conceded map, leave-one-league-out and reliability charts, and a *match story* for
any of the team's matches: xT momentum in 3-minute bins and a cumulative xG race with every goal) and **League DNA**
(80-team style map, league differences in SD units, xT difference vs points: r = 0.80 over 80 teams —
a correlation, not a cause). **Data quality** sits under Research.

Match timelines (`src/features/match_timeline.py` → `artifacts/cross_league/matches/`) store xT per team
and playing minute, every shot and every goal including own goals (read from the raw events, since own goals
are not shots). Their goals reconcile with the official score in all 1,517 matches (unit test). The time
axis is playing time with stoppage time included, so second-half minutes run a few minutes ahead of the
match clock; goal labels use the clock minute (e.g. 45+2').

**Replace a player** (`app/views/recruit.py`): for a departing outfield player, candidates of the same
position group from other teams are ranked by (1 − w) × fingerprint similarity + w × team-style similarity
(cosine of the 17 League DNA measures between the candidate's current team and the buying team; w = 0.25 by
default, adjustable 0–0.5). Only the first term is validated (re-identification, §12.3). The second is an
explicit **hypothesis** — that a player adapts more easily to a team that plays like his old one — and is
not established: the data contain only 38 mid-season moves between these leagues. An exploratory check
on the 19 movers with ≥ 300 minutes in both leagues (prediction: the fingerprint changes more when the new
team's style differs more) gives Spearman 0.15, 95 % CI [−0.36, 0.61] (500 bootstrap resamples) —
inconclusive. The page also shows the
percentile gaps between candidate and departing player and their touch-zone maps; shortlists download as CSV.

**Threat network** (`src/features/pair_threat.py` → `pair_threat.parquet`, `player_spots.parquet`): xT added
by completed open-play passes (StatsBomb recipient) summed per passer → receiver pair; 1,021,195 passes,
43,871 pairs. Shown for the selected team as the 14 strongest pairs among its 12 most-used players, at
each player's mean passing / receiving location. Descriptive: season totals grow with the minutes two
players share and are not adjusted for them.

### 12.5 Game state and the opposition report (added 2026-12-15)

**Game state** (`src/features/game_state.py` → `game_state.parquet`, `game_state.json`): each playing
minute gets each team's score state at its start (own goals included); per team, match and state we sum
minutes, xT gained by completed open-play moves for and against, and shots and StatsBomb xG for and
against (a shot's state counts the goals before it, so a scoring shot belongs to the state before its
goal). Consistency checks: every team-match adds up to the match length; shots and xG for and against both
add up to all 37,888 shots (unit test on a synthetic match).

| Comparison (threat share = xT for ÷ (for + against)) | Share | xG per 90 for |
|---|---|---|
| Within team, trailing − leading, all minutes (80 teams; 78 higher when trailing) | +10.7 pts [9.3, 12.1] | −0.36 [−0.43, −0.30] |
| Within team, trailing − leading, second halves only (79 teams) | +12.8 pts [11.2, 14.3] | −0.19 [−0.27, −0.12] |
| **Within match**, trailing − level (1,092 team-matches, 1,030 matches) | **+12.8 pts [11.8, 13.7]** | +0.29 [0.21, 0.37] |
| Within match, leading − level (the same matches, other side) | −12.8 pts | +0.28 [0.19, 0.38] |

95 % CIs: 1,000 bootstrap resamples of teams (within team) or matches (within match). Reading: in the same
match against the same opponent, a team that falls behind takes about 13 points more of the threat —
consistent with the leading side sitting deeper. Chance creation behaves differently: across matches,
teams create *more* xG per 90 when leading (opponent strength: teams lead most against weak opponents);
within a match both sides create more xG per 90 after the first goal than while level, which also
reflects the minute (level minutes come earlier, and games open up late). All of this is observational —
not the causal effect of a goal.

**Opposition report** (`app/views/opponent.py`): one page per team for any of the 80 teams. League table
from the official scores (points, goal difference, goals; the official La Liga and Serie A tie-breakers use
head-to-head results; Ligue 1 has 3 unreleased fixtures). It checks against the real 2015/16 tables
(Leicester 81, Barcelona 91, Juventus 91; PSG 93 from 37 of 38 matches). Panels: match-by-match xG for and
against with a 5-match rolling difference, shot maps for and against (size = xG, stars = goals, colour = how
the possession began: StatsBomb play pattern grouped as open play, corner / free kick, counter-attack,
penalty), xG per match by origin against the league average, threat share by score state against the
league, the threat network, key players with their out-of-fold role, and a Markdown report download.
Shots now carry location, play pattern and pressure (`shots.parquet`).

**Scout** adds every shot of the player on a half pitch and a volume × quality map (non-penalty shots per
90 vs npxG per shot) against same-group players with ≥ 900 minutes and ≥ 20 non-penalty shots. npxG per
shot describes the chances a player gets, not his finishing.

### 12.6 Expected points, matchups and the player universe (added 2026-12-15)

**Expected points** (`src/models/value/expected_points.py`): each team's goals in a match are modelled as
independent Bernoulli trials, one per shot with p = StatsBomb xG (penalties included, own goals ignored);
the exact Poisson-binomial distributions give P(win / draw / loss) and xPts = 3 P(win) + P(draw).
Over 80 team-seasons, points vs xPts: r = 0.892; mean |points − xPts|
= 6.0. Most above: Atlético Madrid +15.9, Real Madrid +15.1, Leicester City
+14.8; most below: Toulouse −20.1, Aston Villa −14.2, Hellas Verona −14.0. (Same-match RPS
0.178 vs 0.226 for base rates — a description, since the
match's own xG is used.)

*Does xG predict the rest of the season better than the table?* Each team's matches are split in date order;
first-half measures vs second-half points per match (Pearson r, 80 teams, 2,000 bootstrap resamples):

| First half | r with second-half points | minus points (paired) |
|---|---|---|
| Points per match | 0.625 [0.458, 0.746] | — |
| Goal difference | 0.653 [0.489, 0.770] | +0.028 [-0.029, +0.083] |
| xG difference | 0.685 [0.539, 0.782] | +0.060 [-0.039, +0.165] |
| xPts | 0.689 [0.540, 0.788] | +0.064 [-0.032, +0.166] |

The ordering is the one the analytics literature predicts (xG-based measures ahead of points), but with 80
teams the gaps are not significant: **suggestive, not established** on these data.

**Matchup** (Opposition report): your team's xG created per match by possession origin and the opponent's
xG conceded the same way, each as an index (100 = mean of the 80 teams), plus the two teams' 2015/16
meetings with xG. Season averages; not a forecast.

**Player universe** (`src/models/scouting/embedding.py`, page *Player universe*): t-SNE (cosine,
perplexity 30, PCA init, seed 42) of the 52-dimensional fingerprints of 1,366
player-seasons. Trustworthiness (k = 10) 0.985; recall@10 (share of a player's 10
nearest fingerprints that are among his 10 nearest map points) 0.484 vs chance
0.0073: the map's neighbours are real, but about half of the true neighbours sit
elsewhere. Centre-backs and full-backs each form two groups; 2-means on the map gives groups with mean
touch heights 27.7 vs 50.0 (centre-backs, n = 109 / 153) and
15.0 vs 65.0 (full-backs, 133 / 121) on an 80-wide pitch: the fingerprint
separates left- from right-sided defenders.

**Season replays** (`src/models/value/season_sim.py`, Expected points page): every match of each league is
replayed 10,000 times, each team's goals drawn from the exact distribution of its shots (the xPts
model), and each replayed season is ranked by points, goal difference, goals scored (the Premier League and
Ligue 1 rule; La Liga and Serie A use head-to-head first, so their positions are a simplification). Check:
mean simulated points equal xPts for every team within 0.22 points (asserted).
Share of replays won by the actual champion: Leicester City 9.3 %; Barcelona 91.1 %; Paris Saint-Germain 94.9 %; Juventus 58.4 %. Leicester reached their 81 points in
1.6 % of replays (mean 66.2, 90 % between
55 and 77); Arsenal won the most replayed titles
(44.2 %). This describes the chances created and conceded; it is not a
forecast, and finishing or goalkeeping skill (which would make the gap real) is not separated from luck.

**Match centre** (`app/views/match.py`): any of the 1,517 matches — score with each side's xG, the
probability of each result given the match's own shots (the xPts model above: a description of the chances,
not a pre-match forecast), takeaways (share of xG, how likely the actual result was, biggest chance, most xT
added by a player, minutes in front from the game-state table), xT momentum and xG race (the Expected
threat page's charts), both teams' shots on one pitch (home attacking right, away mirrored), and the 10
players with most xT added in the match (`player_matches.parquet`; a player's team is taken from the two
sides of that match). The page offers the same numbers as a Markdown match report.

**Ball regains and set pieces** (`src/features/regains.py`, Opposition report). PROXY: where a team wins
the ball is read from the first on-ball action (pass, carry, shot) of each open-play possession it starts
(play pattern Regular Play or From Counter; restarts excluded), 116,950 possession starts in
all. Per team: starts per match on a 12 × 8 grid, mean height, share in the attacking third, and high starts
that led to a shot in the same possession. Construct check: teams that press more (lower PPDA) should win
the ball higher; Pearson r between mean regain height and PPDA over the 80 teams =
-0.45 [-0.62, -0.24] (2,000 bootstrap
resamples): the expected sign, moderate size. Set pieces: corners and free kicks taken and faced per match
and the xG of the possessions they started (play pattern From Corner / From Free Kick; such a possession
can include a second phase). League-wide means: 5.10 corners per team per match,
0.035 xG per corner, 0.014 per free kick (most free
kicks are taken in a team's own half).

Limits: event data only (no off-ball runs), one historical season, StatsBomb Open Data is
non-commercial. Look-alikes describe playing style; they do not predict how a player would fit a new
team, and age, fee, contract and injuries are not in the data.


## 13. Recent Premier League seasons, 2015/16 → 2026/27 (added 2026-12-15)

Why: StatsBomb Open Data has no recent men's Premier League season (checked 2026-12-15 against its
`competitions.json`: Premier League 2003/04 and 2015/16 only). The official Fantasy Premier League API has
current player data, but its terms forbid "automated systems to access the Game and extract information"
(FPL Terms & Conditions §28(d)) and reserve all Game data to the Premier League (§29), so it is not used.
Recent club-level analysis therefore uses football-data.co.uk (§10's source): match level only, kept local.

`src/models/match_outcome/club_seasons.py` (page *Club seasons 2015–2027*): per club and season, the record,
points per game, position (points, goal difference, goals), shots and shots on target for/against per
match, shot share (TSR), shots-on-target share (SoTR), goals per shot on target, save rate (1 − goals
conceded / shots on target faced; also absorbs blocks and own goals), PDO = 100 × (conversion + save rate),
and market expected points (3 P(win) + P(draw) from the normalised average pre-match odds).
220 complete club-seasons (2015/16–2025/26) plus the season in
progress (results through 2026-12-06).

Checks (each club-season split in date order into its first and last 19 matches; 95 % CIs from
2,000 bootstrap resamples of club-seasons, somewhat optimistic because seasons of one club are
not independent):

| Number | Repeats between halves (r) |
|---|---|
| shot share (TSR) | 0.84 [0.80, 0.88] |
| shots-on-target share | 0.81 [0.76, 0.85] |
| market expected points per game | 0.95 [0.94, 0.96] |
| points per game | 0.70 [0.63, 0.77] |
| goals per shot on target | 0.17 [0.03, 0.30] |
| save rate | 0.11 [-0.02, 0.25] |
| PDO | 0.20 [0.07, 0.32] |

Shot shares and the market repeat; finishing and save rates barely do, so they are mostly noise over half
a season. Predicting second-half points per game from the first half: points 0.705;
shots-on-target share r 0.760, gap to points +0.055 [+0.007, +0.106]; market r 0.769, gap to points +0.064 [+0.017, +0.111]; shot share r 0.726, gap to points +0.021 [-0.038, +0.084]; goal difference
r 0.720, gap to points +0.015 [-0.016, +0.044]; PDO r 0.287, gap to points -0.417 [-0.516, -0.327]. Shots-on-target share and the market beat the points table; shot share and
goal difference are not distinguishable from it.

Arsenal from the same table (data, not interpretation): positions
2015/16 2, 2016/17 5, 2017/18 6, 2018/19 5, 2019/20 8, 2020/21 8, 2021/22 5, 2022/23 2, 2023/24 2, 2024/25 2, 2025/26 1, 2026/27 1 (the last one is the
standing in the season in progress). No players, passes or locations are in this source.

### 13.1 The other four leagues (added 2026-12-15)

The same source covers La Liga (SP1), Serie A (I1), Bundesliga (D1) and Ligue 1 (F1) with the same columns
(checked after download: shots, shots on target, corners, cards and average odds present in every season;
per-team xG from 2026/27 only, as for the Premier League). `python -m src.data.football_data_uk --all-leagues`
downloads them (one request per second, cached; only the current season is refreshed), and `club_seasons.py`
now runs on every league on disk. Same terms, so everything stays local.

Changes needed to treat the leagues fairly:

* **Season length.** A full season is 2 × (clubs − 1) games: 38 with 20 clubs, 34 with 18 (Bundesliga; Ligue 1
  from 2023/24). The halves are 19 + 19 or 17 + 17.
* **Ligue 1 2019/20** was stopped after 27–28 games (COVID-19). It is flagged `curtailed`, ranked on points per
  game as the league did, shown with † on the page and left out of both checks.
* **Gaps in the source.** One Bundesliga match (2024/25) and one Ligue 1 match (2016/17) have no shot counts;
  one Serie A match (2021/22) has no odds. They are left out of those ratios only (counted in the JSON), not
  treated as zero.
* **Names.** football-data abbreviations are spelled out (`OTHER_TEAM_NAMES`, e.g. "M'gladbach" → "Borussia
  Monchengladbach"; the two Ajaccio clubs kept apart).
* **Points deductions** imposed by leagues are not in a results file, so tables are on points from results
  (e.g. Juventus 2022/23 and Everton / Nottingham Forest 2023/24 differ from the official table). Ties are
  broken on goal difference, then goals, which is not every league's rule (head-to-head in La Liga and Serie A).

Sanity check: the computed champion of every completed season matches the real one in all five leagues
(including Leicester 2015/16, Monaco 2016/17, Lille 2020/21 and Leverkusen 2023/24).

Repeatability between the two halves of a season (r, 95 % CI; 2,000 bootstrap resamples of club-seasons):

| League | club-seasons | SoT share | shot share | PDO | goals / SoT | save rate | points per game |
|---|---|---|---|---|---|---|---|
| Premier League | 220 | 0.81 [0.76, 0.85] | 0.84 [0.80, 0.88] | 0.20 [0.07, 0.32] | 0.17 [0.03, 0.30] | 0.11 [-0.02, 0.25] | 0.70 [0.63, 0.77] |
| La Liga | 220 | 0.73 [0.66, 0.78] | 0.69 [0.61, 0.75] | 0.31 [0.19, 0.42] | 0.26 [0.13, 0.38] | 0.28 [0.17, 0.39] | 0.68 [0.60, 0.75] |
| Serie A | 220 | 0.82 [0.78, 0.85] | 0.80 [0.76, 0.84] | 0.29 [0.18, 0.41] | 0.21 [0.07, 0.34] | 0.30 [0.19, 0.41] | 0.72 [0.65, 0.77] |
| Bundesliga | 198 | 0.75 [0.67, 0.81] | 0.77 [0.70, 0.82] | 0.24 [0.10, 0.37] | 0.18 [0.03, 0.32] | 0.14 [0.01, 0.26] | 0.69 [0.59, 0.76] |
| Ligue 1 | 194 | 0.72 [0.64, 0.78] | 0.70 [0.61, 0.76] | 0.36 [0.21, 0.48] | 0.27 [0.12, 0.40] | 0.27 [0.14, 0.40] | 0.68 [0.59, 0.74] |
| **All five** | **1,052** | **0.77 [0.75, 0.79]** | **0.77 [0.75, 0.80]** | **0.28 [0.22, 0.33]** | **0.23 [0.17, 0.29]** | **0.24 [0.19, 0.30]** | **0.69 [0.66, 0.72]** |

Predicting second-half points per game from the first half (r; paired gap to first-half points per game with
its 95 % CI):

| League | points | SoT share | market | shot share | goal difference |
|---|---|---|---|---|---|
| Premier League | 0.705 | 0.760, +0.055 [+0.007, +0.106] | 0.769, +0.064 [+0.017, +0.111] | 0.726, +0.021 [-0.038, +0.084] | 0.720, +0.015 [-0.016, +0.044] |
| La Liga | 0.678 | 0.695, +0.017 [-0.039, +0.070] | 0.798, +0.120 [+0.071, +0.171] | 0.617, -0.061 [-0.138, +0.013] | 0.728, +0.050 [+0.015, +0.080] |
| Serie A | 0.719 | 0.765, +0.046 [+0.000, +0.091] | 0.802, +0.083 [+0.045, +0.127] | 0.751, +0.032 [-0.020, +0.084] | 0.756, +0.037 [+0.009, +0.064] |
| Bundesliga | 0.687 | 0.700, +0.013 [-0.037, +0.070] | 0.770, +0.083 [+0.024, +0.152] | 0.720, +0.033 [-0.028, +0.103] | 0.696, +0.009 [-0.024, +0.044] |
| Ligue 1 | 0.676 | 0.691, +0.015 [-0.042, +0.072] | 0.756, +0.081 [+0.025, +0.150] | 0.639, -0.037 [-0.111, +0.037] | 0.695, +0.019 [-0.012, +0.054] |
| **All five** | **0.694** | **0.725, +0.031 [+0.007, +0.055]** | **0.779, +0.085 [+0.063, +0.109]** | **0.693, -0.001 [-0.029, +0.029]** | **0.718, +0.024 [+0.010, +0.038]** |

What this changes in §13's reading: the bookmakers' expectation beats the points table **in every league**.
Shots-on-target share beats it clearly only in the Premier League; in the other leagues alone the gap is not
distinguishable from zero, and pooled it is small but reliable (+0.031). Finishing, save rate and PDO repeat
weakly everywhere (r 0.11–0.36), so "hot finishing fades" holds in all five leagues. The pooled intervals are
somewhat optimistic: seasons of the same club are not independent.

## 14. Fan and analyst views (added 2026-12-15; `app/streamlit_app.py`, `app/views/overview.py`, `app/views/learn.py`)

The dashboard opens in a **Fan** view; a switch in the sidebar (or `?mode=analyst` in the address) gives the
**Analyst** view. Nothing is computed differently; the views differ in how much is shown.

* **Fan view.** Seven pages in four plain-language sections (Start · This season · Relive 2015/16 ·
  Learn); the dataset selector and the build status are hidden. Home answers "how is my club doing?" for any
  of the 96 clubs in the big five leagues this season (position, points, record, last five results; title and
  top-four chances from that league's season simulation, §10.1), then six
  question-shaped entry points and six "Did you know?" facts. Every number on Home is read from the saved
  results; a fact whose artifact is missing is left out.
* **Fan pages read headline → one chart → more** (2026-12-15). Each fan page shows a few key findings in plain
  words and its main chart; the other charts sit behind a closed "More…" box that is only computed when
  opened, and the limitation text behind "How far can you trust this?". The *Players* page joins Scout,
  Replace a player and Player universe as three tabs (only the open tab is computed). Its main chart is a
  percentile "pizza" of eleven measures in three groups (attacking, on the ball, defending), each against the
  player's position group in the four leagues, said as "top x %"; the measures and percentiles are the
  Scout page's. For fans, *Replace a player* ranks by style similarity only (the validated part); the
  team-style weighting (a hypothesis) stays in the Analyst view and in "More". The fan title-race page has no
  Model evaluation tab; one sentence gives the test result instead. The Analyst view keeps its layout and numbers.
* **Analyst view.** All 20 pages, the dataset selector and the build status, as before.
* **Learn the numbers.** 24 terms (xG, xA, xT, PDO, xPts, season replays, title odds week by week, market
  expectation, Dixon-Coles, Brier score,
  PPDA, the regains proxy, game state, fingerprints, roles, the player map, R-GCN, AUC, RPS, bootstrap
  intervals, ...). Each has a one-line explanation, how SquadSync computes it, a sentence of validation
  generated from the artifacts at run time (never typed in), a caveat and links to the pages that use it.
  Search and topic filter; the fan view folds the method detail into an expander.
* **Phone layout.** The sidebar starts collapsed on narrow screens; topic and league filters use wrapping
  pills. Checked at 375 px: no element wider than the screen on Home, Learn and Club seasons.

