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

| Model | Test AUC | Test log loss | Test Brier | Ext AUC [95 % CI by match] | Ext log loss | Ext ECE |
|---|---|---|---|---|---|---|
| LogReg · distance + angle | 0.737 | 0.292 | 0.083 | 0.727 [0.668, 0.786] | 0.319 | 0.013 |
| LogReg · all features | 0.799 | 0.267 | 0.076 | 0.767 [0.706, 0.822] | **0.297** | 0.025 |
| **Neural MLP** | **0.802** | **0.266** | 0.076 | **0.771 [0.712, 0.826]** | 0.298 | 0.022 |
| StatsBomb xG (reference) | 0.806 | 0.263 | 0.075 | 0.787 [0.727, 0.841] | 0.289 | 0.014 |

MLP across 5 seeds: test AUC 0.802 ± 0.001, external 0.768 ± 0.002. Top permutation importances:
goal angle, body part, nearest defender, defenders in the shooting cone, log distance.
Training is single-threaded, which makes repeated runs on the *same* machine consistent; across
machines the results differ slightly (re-run 2026-12-06: test AUC 0.799, external AUC 0.775).
Note also that `one_on_one` and `open_goal` are StatsBomb annotator judgements made at the moment
of the shot — legitimate pre-shot inputs, but subjective labels rather than measurements.

**Interpretation:** the MLP and the full-feature logistic regression are statistically
indistinguishable (overlapping CIs; the MLP has marginally higher AUC, the logistic regression
marginally lower external log loss). Both clearly beat distance + angle, and both stay a little
below StatsBomb's commercial model, which uses richer inputs. Freeze-frame features carry real
signal: defender position and cone occupancy rank among the top features.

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
