# SquadSync — demo script for the four-league features (Phase A, 2026-12-14)

About 8 minutes. Start the dashboard from the project root:

```powershell
streamlit run app/streamlit_app.py
```

Numbers below are read from the saved artifacts (`artifacts/cross_league/`, `artifacts/data_quality/`);
if the pipeline is re-run they reproduce exactly (fixed seed 42, no training randomness in these modules).

## 1. Data you can trust — *Research → Data quality* (1 min)
* "Before any model: 1,517 matches, 5.3 million events, four leagues. We check the data against
  itself." Point at the green / red grid.
* **78 of 84 checks pass.** The red ones are explained: 3 Ligue 1 fixtures StatsBomb never released, and
  a lineup quirk (an injured player "returns" when his substitute comes on).
* The check also **found a real bug**: StatsBomb spells Marseille and Caen differently in the events
  and the match file; after unifying names by team ID, event goals match the official score in every match.

## 2. Expected threat — *Four leagues → Expected threat (xT)* (2 min)
* Left pitch: the value of having the ball in each zone. "Danger rises steeply only in the last 20 m."
* Right pitch: where the focus team creates more threat than its league's average team.
* **Honest result:** leave-one-league-out, xT does *not* beat plain distance to goal as a location
  score (AUC 0.728–0.748 vs 0.730–0.749). Its job is to value *moves* — a pass from a poor zone to a
  good one — not to rank spots.
* Player xT per 90 is a stable trait: split-half Spearman 0.81 [0.79, 0.83].
* Scroll to **Threat network** (e.g. Arsenal: Özil → Giroud) and **Match story**: choose a match, show
  the momentum bars and the xG race (default for Arsenal: Leicester 2–5 Arsenal, Sánchez hat-trick).

## 3. Scouting — *Four leagues → Scout* (2 min)
* The landscape: every attacker of four leagues; right = moves the ball into danger, up = shots and
  chances. Neymar, Messi and Di María at the top right.
* Pick a player; show percentile bars, his 30 most dangerous actions on the pitch, the form chart.
* **Why trust the look-alikes:** the fingerprint from autumn finds the same player in spring 39 % of the
  time at rank 1 among 1,198 players (chance: 0.08 %), 66 % in the top 5. Volume alone manages 10 %.
* Next to the form chart: **role probabilities** (Neymar: winger 99 %). A model that never saw the player reads
  his role from the fingerprint: 83.5 % accuracy over 8 roles, vs 81.5 % from location alone — most of a role
  is *where* you are; the fingerprint helps mainly on the small roles (macro-F1 0.72 vs 0.63).
* Compare with any player: radar, biggest gaps, and where each has the ball (zone maps with overlap).

## 4. Recruitment — *Four leagues → Replace a player* (1.5 min)
* Arsenal, Alexis Sánchez leaving → Neymar, Coutinho, Insigne, Pedro …
* Explain the slider: player style similarity is validated; "comes from a team that plays like ours" is
  an explicit hypothesis (tag *Hypothetical*), not tested — only 38 mid-season moves in the data.
* Toggle **Same role only** to keep wingers for a winger (not any attacker).
* Download the shortlist as CSV.

## 4a. Match centre (30 s)
* Leicester 2–5 Arsenal: xG 1.60–3.28; with these chances Arsenal win 74 % of the time, draw 15 %, lose 11 %.
  Momentum bars, the xG race and both teams' shots on one pitch; Cazorla and Özil added the most threat.

## 4b. Opposition report — *Four leagues → Opposition report* (1 min)
* Pick a team (e.g. Leicester City): table position from official scores, xG story match by match, where
  they shoot from and where they let opponents shoot (colour = corner / free kick, counter, open play).
* **Game state:** in the same match, a team that falls behind takes about 13 points more of the threat
  (+12.8 [11.8, 13.7]) — the leading side sits deeper. Arsenal barely change (62 % behind vs 64 % level):
  they dominate anyway. Observational, not causal.
* Download the one-page report (Markdown).

* Scroll to the regain map: where the opponent wins the ball compared with the league's average team
  (a labelled proxy: first action of each open-play possession), and the corner / free-kick index.
  Examiner question "how do you know it measures pressing?" → r with PPDA over 80 teams, on the panel.

## 4c. Expected points — *Four leagues → Expected points* (1 min)
* Leicester City won the league with 81 points but their chances were worth about 66: +14.8, third-highest
  of 80 teams (Atlético +15.9, Real Madrid +15.1). Toulouse got 20 points fewer than their chances.
* Honest test: first-half xG difference predicts second-half points slightly better than first-half points
  (r 0.69 vs 0.63), but the gap's CI includes zero with 80 teams.

* Scroll to the replay heatmap: replaying the Premier League 10,000 times from its chances,
  Leicester win 9 % of titles and Arsenal 44 %.
  Say clearly: this describes chances, not quality — finishing and goalkeeping are not separated from luck.

## 4d. Player universe (30 s)
* All 1,366 players on one map; the groups are the roles. Centre-backs and full-backs split into left- and
  right-sided players — the model found that on its own (checked: mean touch height 28 vs 50 and 15 vs 65).
* Trustworthiness 0.985, but only 48 % of true neighbours kept — use Scout for exact look-alikes.

## 4e. Club seasons 2015–2027 (45 s) — recent data
* Arsenal: positions 2015/16 → now in one chart, with the bookmakers' expectation as diamonds.
* Switch the league pills (La Liga, Serie A, Bundesliga, Ligue 1): every club of the big five leagues; Ligue 1
  2019/20 carries † (stopped early, ranked on points per game).
* Shots-on-target share chart: the club against the range of all clubs in its league each season.
* Bottom row: which numbers repeat (shot shares yes, finishing and saves hardly) and what predicts the
  last 19 games (SoT share beats the table: +0.055 [+0.007, +0.106]).
* If asked "why no recent player data?": StatsBomb's free data has no recent Premier League season, and
  the FPL API's terms forbid automated extraction (§28(d)). We checked and did not use it.

## 4e+. Title race, any big-five league (45 s)
* *Table & title race*: switch the league pills. Bundesliga and Ligue 1 show a Play-off column (16th).
* Serie A and Bundesliga: the simulation's favourite is not the current leader (three years of results
  count, recent ones more). Say that this is the model's assumption, not team news.
* *Model evaluation* → "Same model, five leagues": beats the base rate in 5 of 5, behind the bookmakers in
  5 of 5. Lower RPS in some leagues means easier-to-call matches, not a better model.
* *Title race over time*: Serie A → 2024/25 → Title. Napoli had about 1 % in August and only became
  favourites for good on 28 Apr 2025; Inter fell from 85 %. Every point uses only results before that week.
* "Were these odds any good?": clubs given about 80 % won the title 79 % of the time (15 finished seasons);
  the ratings beat the table alone for top 4 and relegation, not clearly for the title.

## 4f. Fan view and Learn (45 s)
* The app opens in the Fan view: Home shows "this season" for any club of the five leagues and six
  question cards; "Learn the numbers" explains xG, xT, PDO and the rest, each with a validation sentence
  read from the saved results.
* *Players* → Neymar: the pizza shows "top 1 %" for passing and carrying into danger; the closest style is
  Alexis Sánchez. Every fan page shows its main chart first and keeps the rest behind "More".
* Switch the sidebar to Analyst for all 20 pages (or open the app with `?mode=analyst`).

## 5. League DNA (1 min)
* 80 teams on one style map (two principal components, 53 % + 12 % of variance).
* Leagues differ most on PPDA (a pressing proxy). xT difference vs points: r = 0.80 — a correlation,
  not a cause.

## Questions examiners may ask

| Question | Short answer |
|---|---|
| Is this tracking data? | No. StatsBomb event data: where the ball was and what happened. No off-ball runs; positions on our maps are where a player had the ball. |
| Why 2015/16? | It is the only recent season with full open data for four big leagues (StatsBomb Open Data, non-commercial licence). |
| How do you know the similarity is not random? | The re-identification test: same player, different matches, found at rank 1 in 39 % of cases among 1,198 (chance 0.08 %), with a bootstrap 95 % CI of [36.3, 42.5]. |
| How well does the role model work? | 83.5 % accuracy, 8 outfield roles, players held out in cross-validation (5-fold GroupKFold). Location alone gives 81.5 %, so the gain is small (+2.0 points, CI [0.0, 3.9]); macro-F1 improves clearly (+0.08 [0.04, 0.11]). Wide and attacking midfielders are hardest. |
| Is the game-state effect causal? | No. It is an association in observational data. Comparing the same team in the same match removes opponent strength, but level minutes come earlier in matches, so the minute is still mixed in. |
| Doesn't team context inflate that? | Partly. Most players stay at one club for both halves, so the team's system is part of the fingerprint. Across leagues (19 players who moved in January) the median rank is 9 of ~447 — far above chance but much weaker. |
| Why does xT not beat distance to goal? | Because as a pure location score both mostly measure closeness to goal. We report that instead of hiding it; xT is used for valuing moves (end minus start), where distance alone has no notion of "progress". |
| What does "team style similarity" in recruitment prove? | Nothing yet — it is labelled as a hypothesis. We checked it on the 19 players who changed league in January: Spearman 0.15, 95 % CI [−0.36, 0.61] — inconclusive. A real test needs many observed transfers. |
| Can it be used commercially? | Not with StatsBomb Open Data (non-commercial, attribution). A licensed feed would be needed. |
