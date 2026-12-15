"""
Cached data / artifact loaders for the Streamlit dashboard.

The active event dataset comes from src.config (SQUADSYNC_DATASET), which the
entry script sets before importing this module. Every cache is keyed by the
FULL FILE PATH or by the dataset name, so switching datasets can never serve
one dataset's tables for the other.
"""

import json

import pandas as pd
import streamlit as st

from src.config import (ARTIFACTS_DIR, DATASET, DATASETS, DEFAULT_DATASET, GNN_DIR, PRIMARY_LABEL, PRIMARY_TEAM,
                        PROCESSED_DIR, PROJECT_ROOT, RESULTS_DIR, XG_DIR, dataset_dirs)

COMPAT_DIR = ARTIFACTS_DIR / "compatibility"
MATCH_OUTCOME_DIR = PROJECT_ROOT / "artifacts" / "match_outcome"

LEAGUE_NAMES = {"epl": "Premier League", "laliga": "La Liga", "seriea": "Serie A", "bundesliga": "Bundesliga",
                "ligue1": "Ligue 1"}
SHORT_LABEL = {"leverkusen_2023_24": "Bundesliga 2023/24 · Leverkusen", "epl_2015_16": "Premier League 2015/16",
               "arsenal_2003_04": "Premier League 2003/04 · Arsenal"}
FULL_SEASON = {"epl_2015_16": True, "leverkusen_2023_24": False, "arsenal_2003_04": False}

REQUIRED = {
    "Event tables": (PROCESSED_DIR / "passes.csv", "python -m src.data.build_event_tables"),
    "Interaction tables": (PROCESSED_DIR / "player_match_roles.csv", "python -m src.features.interaction_features"),
    "GCN passing-link model": (GNN_DIR / "t3" / "season_pair_scores.csv",
                               "python -m src.models.gnn.train_compatibility && python -m src.models.gnn.inference"),
    "Role-aware compatibility": (COMPAT_DIR / "season_compatibility.csv",
                                 "python -m src.models.compatibility.train_role_compat"),
    "Neural xG model": (XG_DIR / "xg_mlp.pt", "python -m src.models.xg.train_xg"),
}


def dataset_ready(name):
    processed, artifacts, _ = dataset_dirs(name)
    return (processed / "passes.csv").exists() and (artifacts / "compatibility" / "season_compatibility.csv").exists()


def available_datasets():
    return [d for d in DATASETS if dataset_ready(d)]


def missing_artifacts():
    return {k: cmd for k, (path, cmd) in REQUIRED.items() if not path.exists()}


def is_full_season():
    return FULL_SEASON.get(DATASET, False)


# ---------------------------------------------------------------------------
# generic readers (keyed by absolute path)
# ---------------------------------------------------------------------------

@st.cache_data(show_spinner=False, max_entries=64)
def read_csv(path_str, mtime=None):
    """mtime is part of the cache key, so a rebuilt file is read again without restarting the server."""
    return pd.read_csv(path_str, low_memory=False)


@st.cache_data(show_spinner=False, max_entries=64)
def read_json(path_str, mtime=None):
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def _load(path):
    if not path.exists():
        return None
    m = path.stat().st_mtime
    return read_json(str(path), m) if path.suffix == ".json" else read_csv(str(path), m)


def csv(name):
    return read_csv(str(PROCESSED_DIR / name))


def gnn(tag, name):
    return _load(GNN_DIR / tag / name)


def compat(name):
    return _load(COMPAT_DIR / name)


def xg(name):
    return _load(XG_DIR / name)


def match_outcome(name, league="epl"):
    """artifacts/match_outcome/ (Premier League and the shared club_seasons/ folder) or its {league}/ subfolder."""
    return _load((MATCH_OUTCOME_DIR if league == "epl" else MATCH_OUTCOME_DIR / league) / name)


def leagues_with_model():
    """League keys, in LEAGUE_NAMES order, whose Dixon-Coles title race has been built."""
    return [k for k in LEAGUE_NAMES if match_outcome("metrics.json", k) is not None]


def other_dataset(name, rel):
    """An artifact of ANY dataset (replication page)."""
    return _load(dataset_dirs(name)[1] / rel)


def results(league="epl"):
    """football-data.co.uk results, one row per match (local only)."""
    p = RESULTS_DIR / f"{league}_matches.csv"
    return read_csv(str(p), p.stat().st_mtime) if p.exists() else None


def team_results(league="epl"):
    """football-data.co.uk, one row per team per match (local only); league = epl, laliga, seriea, bundesliga,
    ligue1."""
    p = RESULTS_DIR / f"{league}_team_matches.csv"
    return read_csv(str(p), p.stat().st_mtime) if p.exists() else None


def manifest():
    return _load(PROCESSED_DIR / "data_manifest.json") or {}


# ---------------------------------------------------------------------------
# heavier objects (keyed by dataset)
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Loading interaction data ...", max_entries=3)
def interaction_data(dataset=DATASET):
    from src.models.compatibility.data import InteractionData
    return InteractionData()


@st.cache_data(show_spinner=False, max_entries=3)
def season_profiles(dataset=DATASET):
    d = interaction_data(dataset)
    return d.profiles(d.matches["match_id"].tolist())


@st.cache_resource(show_spinner=False, max_entries=3)
def xg_predictor(xg_dir_str=str(XG_DIR)):
    from pathlib import Path

    from src.models.xg.xg_model import XGPredictor
    return XGPredictor(Path(xg_dir_str))


@st.cache_data(show_spinner=False, max_entries=6)
def _match_options(path_str):
    m = pd.read_csv(path_str).sort_values(["match_date", "match_id"])
    m["label"] = (m["match_date"].astype(str) + "  ·  " + m["home_team"] + " " + m["home_score"].astype(str)
                  + "–" + m["away_score"].astype(str) + " " + m["away_team"])
    return m


def match_options(team=None):
    m = _match_options(str(PROCESSED_DIR / "matches.csv"))
    if team:
        m = m[(m["home_team"] == team) | (m["away_team"] == team)]
    return m


def teams():
    t = sorted(csv("appearances.csv")["team"].unique())
    return [PRIMARY_TEAM] + [x for x in t if x != PRIMARY_TEAM]


SHORT_TEAM = {
    "Manchester City": "Man City", "Manchester United": "Man Utd", "Tottenham Hotspur": "Spurs",
    "West Bromwich Albion": "West Brom", "Brighton & Hove Albion": "Brighton", "Wolverhampton Wanderers": "Wolves",
    "Nottingham Forest": "Forest", "Crystal Palace": "Palace", "Queens Park Rangers": "QPR",
    "Sheffield United": "Sheffield Utd", "Sheffield Wednesday": "Sheffield Wed", "West Ham United": "West Ham",
    "Aston Villa": "Villa", "Borussia Mönchengladbach": "Gladbach", "Bayern Munich": "Bayern",
}
_DROP_PREFIX = {"AFC", "FC", "1.", "Bayer", "Borussia", "VfL", "VfB", "SC", "SV", "TSG", "RB", "FSV", "Eintracht"}
_DROP_SUFFIX = {"City", "United", "Town", "FC", "AFC", "Athletic", "Rovers", "Albion", "Hotspur"}


def short(name):
    """Short, unambiguous team label for charts (e.g. 'Man City' and 'Leicester', never two 'City')."""
    name = str(name)
    if name in SHORT_TEAM:
        return SHORT_TEAM[name]
    words = name.split()
    while len(words) > 1 and words[0] in _DROP_PREFIX:
        words = words[1:]
    while len(words) > 1 and words[-1] in _DROP_SUFFIX:
        words = words[:-1]
    return " ".join(words)


def team_matches_played():
    ts = csv("team_match_stats.csv")
    return ts.groupby("team")["match_id"].nunique().to_dict()


__all__ = ["DATASET", "DEFAULT_DATASET", "PRIMARY_TEAM", "PRIMARY_LABEL", "PROCESSED_DIR", "ARTIFACTS_DIR"]


def position_group(pos):
    """Coarse position group used for like-for-like comparisons."""
    p = str(pos)
    if p == "Goalkeeper":
        return "Goalkeeper"
    if "Center Back" in p:
        return "Centre-back"
    if p.endswith("Back"):
        return "Full-back"
    if "Defensive Midfield" in p or "Center Midfield" in p:
        return "Central midfielder"
    if p in ("Center Attacking Midfield", "Left Attacking Midfield", "Right Attacking Midfield"):
        return "Attacking midfielder"
    if "Wing" in p or p in ("Left Midfield", "Right Midfield"):
        return "Winger"
    if "Forward" in p or "Striker" in p:
        return "Forward"
    return "Other"
