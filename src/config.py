"""
Central configuration for SquadSync.

All paths are resolved relative to the project root, so every module works
regardless of the current working directory (Windows or Linux).

Dataset switch
--------------
Every module reads its tables from PROCESSED_DIR and writes models to
ARTIFACTS_DIR. Which event dataset those point to is chosen by the
environment variable SQUADSYNC_DATASET (see DATASETS below):

    # Windows PowerShell
    $env:SQUADSYNC_DATASET = "epl_2015_16"
    python -m src.data.build_event_tables --xg-pool none

Unset (default) = "leverkusen_2023_24", which keeps the original flat folders
data/processed/ and artifacts/ exactly as before. Every other dataset gets its
own data/processed/datasets/<key>/, artifacts/datasets/<key>/ and
reports/figures/datasets/<key>/, so datasets never overwrite each other.
"""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw" / "statsbomb"
RESULTS_RAW_DIR = DATA_DIR / "raw" / "football_data_uk"
RESULTS_DIR = DATA_DIR / "processed" / "match_results"
REPORTS_DIR = PROJECT_ROOT / "reports"

# ---------------------------------------------------------------------------
# Event datasets (StatsBomb Open Data). Full-season leagues are preferred:
# single-team releases (Leverkusen, Arsenal 2003/04) give every opponent only
# one or two matches, which biases opponent profiles.
# ---------------------------------------------------------------------------
DEFAULT_DATASET = "leverkusen_2023_24"
DATASETS = {
    "leverkusen_2023_24": {
        "competition": (9, 281), "team": "Bayer Leverkusen",
        "label": "Bayer Leverkusen - 1. Bundesliga 2023/24 (StatsBomb Open Data)",
        "coverage": "single team: all 34 Leverkusen matches, both teams' events",
    },
    "epl_2015_16": {
        "competition": (2, 27), "team": "Arsenal",
        "label": "Premier League 2015/16 - all 380 matches (StatsBomb Open Data)",
        "coverage": "full season: 20 teams x 38 matches",
    },
    "arsenal_2003_04": {
        "competition": (2, 44), "team": "Arsenal",
        "label": "Arsenal - Premier League 2003/04 (StatsBomb Open Data)",
        "coverage": "single team: all 38 Arsenal matches",
    },
    # Phase A (2026-12-14): the other 2015/16 full seasons StatsBomb released. "team" is only the
    # default focus team of the dashboard; every team's matches are included.
    "laliga_2015_16": {
        "competition": (11, 27), "team": "Barcelona",
        "label": "La Liga 2015/16 - all 380 matches (StatsBomb Open Data)",
        "coverage": "full season: 20 teams x 38 matches",
    },
    "seriea_2015_16": {
        "competition": (12, 27), "team": "Juventus",
        "label": "Serie A 2015/16 - all 380 matches (StatsBomb Open Data)",
        "coverage": "full season: 20 teams x 38 matches",
    },
    "ligue1_2015_16": {
        "competition": (7, 27), "team": "Paris Saint-Germain",
        "label": "Ligue 1 2015/16 - 377 of 380 matches released (StatsBomb Open Data)",
        "coverage": "full season minus 3 matches StatsBomb did not release",
    },
}

# The four 2015/16 full-season leagues, used together for cross-league work (src/data/multi_league.py).
BIG_LEAGUES_2015_16 = ["epl_2015_16", "laliga_2015_16", "seriea_2015_16", "ligue1_2015_16"]

DATASET = os.environ.get("SQUADSYNC_DATASET", "").strip() or DEFAULT_DATASET
if DATASET not in DATASETS:
    raise ValueError(f"Unknown SQUADSYNC_DATASET '{DATASET}'. Choose one of: {', '.join(DATASETS)}")
_DS = DATASETS[DATASET]



def dataset_dirs(name):
    """(processed, artifacts, figures) folders of any dataset, independent of the active one."""
    if name == DEFAULT_DATASET:
        return DATA_DIR / "processed", PROJECT_ROOT / "artifacts", REPORTS_DIR / "figures"
    return (DATA_DIR / "processed" / "datasets" / name, PROJECT_ROOT / "artifacts" / "datasets" / name,
            REPORTS_DIR / "figures" / "datasets" / name)


PROCESSED_DIR, ARTIFACTS_DIR, FIGURES_DIR = dataset_dirs(DATASET)

GNN_DIR = ARTIFACTS_DIR / "gnn"
XG_DIR = ARTIFACTS_DIR / "xg"

# Global seed used by every training script.
SEED = 42

# ---------------------------------------------------------------------------
# Data sources: StatsBomb Open Data (https://github.com/statsbomb/open-data)
# ---------------------------------------------------------------------------

STATSBOMB_BASE_URL = (
    "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
)

# Primary competition used for team / player / network intelligence, taken
# from the selected dataset. The default is the competition the original
# pipeline used (src/data/build_player_dataset.py: COMPETITION_ID = 9,
# SEASON_ID = 281): every Bayer Leverkusen match of 2023/24.
PRIMARY_COMPETITION = _DS["competition"]
PRIMARY_TEAM = _DS["team"]
PRIMARY_LABEL = _DS["label"]

# Additional men's competitions used ONLY to build the shot dataset for the
# neural xG model: full-season leagues and complete tournaments (Barcelona-only
# La Liga seasons are excluded to avoid single-team bias; Bundesliga 2015/16 is the
# one single-team release kept, 34 matches).
_XG_POOL_ALL = [
    (9, 27),     # 1. Bundesliga 2015/2016 - only Leverkusen's 34 matches are released (checked 2026-12-06)
    (2, 27),     # Premier League 2015/2016
    (11, 27),    # La Liga 2015/2016
    (12, 27),    # Serie A 2015/2016
    (7, 27),     # Ligue 1 2015/2016
    (43, 3),     # FIFA World Cup 2018
    (43, 106),   # FIFA World Cup 2022
    (55, 43),    # UEFA Euro 2020
    (55, 282),   # UEFA Euro 2024
    (223, 282),  # Copa America 2024
    (1267, 107), # African Cup of Nations 2023
]
# The xG model's external test set is the primary competition, so that
# competition is never part of its training pool (prevents leakage, e.g.
# for epl_2015_16, whose shots would otherwise be in both).
XG_POOL_COMPETITIONS = [c for c in _XG_POOL_ALL if c != PRIMARY_COMPETITION]

# Smaller preset for faster reproduction on a laptop (~300 matches).
XG_POOL_COMPACT = [
    (43, 3), (43, 106), (55, 43), (55, 282), (223, 282), (1267, 107),
]

# StatsBomb pitch geometry (yards). Every team attacks towards x = 120.
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
GOAL_CENTER = (120.0, 40.0)
LEFT_POST = (120.0, 36.0)
RIGHT_POST = (120.0, 44.0)


def ensure_dirs():
    for d in [RAW_DIR / "events", RAW_DIR / "lineups", RAW_DIR / "matches",
              PROCESSED_DIR, GNN_DIR, XG_DIR, FIGURES_DIR]:
        d.mkdir(parents=True, exist_ok=True)
