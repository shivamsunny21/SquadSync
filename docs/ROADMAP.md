# SquadSync roadmap (started 2026-12-14)

Goal: an evidence-first football analyst — scouting, chemistry, match prediction and opponent
reports — where every number on screen can be traced to data, a baseline and an uncertainty.

Status labels: implemented and tested / implemented but unverified / experimental / planned /
blocked by data / future research.

## Lessons taken from the parallel team implementation (end-sem report, FastAPI + React)
* A data-quality report is a deliverable in its own right (reconciliation counts, zero-failure checks).
* Serve models through an API and test that served predictions equal the saved test predictions.
* A global "as of" date: every view uses only data from before that date.
* Product-style ranking metrics (Recall@k, NDCG) — but always next to a random and a simple
  baseline, with confidence intervals (that report gives none, so its 90 %+ scores cannot be judged).
* Player-holdout evaluation for any player-level model (test players never seen in training).
* Pitch-first visuals, per-model agreement, CSV export.

## Phases

| Phase | Scope | Status |
|---|---|---|
| 0 | Project working rules (kept local), this roadmap | implemented and tested |
| A | StatsBomb 2015/16 full seasons: Premier League, La Liga, Serie A, Ligue 1 as datasets; cross-league loader; data-quality report (78 / 84 checks pass) | implemented and tested |
| B | **Done 2026-12-14:** Expected Threat (xT) with leave-one-league-out validation and player reliability; player value per 90; style fingerprints with a re-identification test; team style map; dashboard pages Scout, Expected threat, League DNA, Data quality (METHODOLOGY §12). **Still planned:** lineup-cleaning rule for StatsBomb's "injured player returns" quirk and one rebuild of all four leagues; **Also done:** role classifier with player-holdout (§12.3), pair "threat created together" (threat network, descriptive), match timelines | partly implemented and tested |
| C | **Done 2026-12-14:** "Replace a player" page (validated style similarity + an explicitly untested team-style term). **Still planned:** a test of the team-style term, leave-one-league-out validation of compatibility; ranking metrics with baselines and CIs | partly implemented |
| D | FastAPI service + OpenAPI + API tests + served-vs-saved reproduction test; pitch-first UI, as-of slider, CSV/PDF export | planned |
| E | AI analyst: tool-calling chat over SquadSync functions, every number from a tool call, tool trace shown. Backend (hosted LLM API vs local model) to be decided by the user | planned |
| F | Live match-week predictions logged before kick-off (forward track record); opponent scouting PDF | planned |
| G | Report and viva material: SWOT, SRS, UML, literature review, results | planned |

## Known limits that the plan does not remove
* StatsBomb Open Data is historical and non-commercial; commercial use would need a licensed feed.
* One season (2015/16) per league: only 38 mid-season moves between these leagues are observed, so
  hypothetical "fit" of a player in a new squad stays experimental.
* Event data has no off-ball movement.
