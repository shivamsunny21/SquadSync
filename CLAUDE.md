# SquadSync — rules for Claude Code sessions

SquadSync is a UPES B.Tech CSE (AI/ML) major project: football tactical intelligence from
StatsBomb Open Data (events) plus football-data.co.uk results. Team: Shivam Venkatesh, Suvrat
Joshi, Sushant Jaiswal; mentor Prof. Lalit Sachan. Plan of record: `docs/ROADMAP.md`.
Methods and every reported number: `docs/METHODOLOGY.md`. Change log: `docs/CHANGES.md`.

## How to run (Windows)
* Python: `venv\Scripts\python.exe` (torch, streamlit 1.67, plotly, pytest, pyarrow, mplsoccer
  are installed). Run modules from the project root with `python -m`, set
  `PYTHONIOENCODING=utf-8`. Do not reinstall packages that are already there.
* Dataset switch: environment variable `SQUADSYNC_DATASET` (keys in `src/config.py: DATASETS`).
  Unset = `leverkusen_2023_24` in the flat `data/processed/` and `artifacts/`; every other
  dataset lives in `data/processed/datasets/<key>/` and `artifacts/datasets/<key>/`.
* Tests: `python -m pytest -q tests`. Dashboard: `python -m streamlit run app/streamlit_app.py`
  (restart it after editing `app/` or `src/`; view modules are cached).

## Integrity rules (non-negotiable)
* Never invent statistics, fixtures, live scores, player data or model results, and never relabel
  one team's data as another team's (e.g. Arsenal).
* Do not fabricate tracking data. Event data cannot observe off-ball movement: label proxies
  explicitly and never claim event data measures what it cannot.
* Do not claim to have inspected, executed or validated anything that was not actually done.
* Report every model against a simple baseline with uncertainty (bootstrap CIs), and report
  negative results as found.
* Status labels: implemented and tested / implemented but unverified / experimental / planned /
  blocked by data / future research.
* Do not rebuild completed modules from scratch without an explicit, justified reason; do not
  overwrite working files without explaining why.

## Data and licences
* StatsBomb Open Data: non-commercial research with attribution ("Data provided by StatsBomb").
  Raw JSON is cached in `data/raw/statsbomb/` (git-ignored).
* football-data.co.uk ("All Rights Reserved"): raw and derived files stay local and are never
  committed (`data/raw/football_data_uk/`, `data/processed/match_results/`, `artifacts/match_outcome/`).
* Impect data needs the whole team's explicit consent before any download.
* Before any new source becomes a dependency, verify access, licence/terms and field coverage.
* Never expose API keys or credentials (`.env`, `.streamlit/secrets.toml` are git-ignored).

## Git
* Significant work goes on a feature branch. Ask the user before every push (the repo is public).
* Commit messages: plain, no `Co-Authored-By: Claude` trailer and no "Generated with Claude Code"
  footer in commits or pull requests.
