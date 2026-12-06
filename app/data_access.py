"""Cached data / artifact loaders for the Streamlit dashboard."""

import json

import pandas as pd
import streamlit as st

from src.config import ARTIFACTS_DIR, GNN_DIR, PRIMARY_TEAM, PROCESSED_DIR, XG_DIR

COMPAT_DIR = ARTIFACTS_DIR / "compatibility"

REQUIRED = {
    "Event tables": (PROCESSED_DIR / "passes.csv", "python -m src.data.build_event_tables"),
    "Interaction tables": (PROCESSED_DIR / "player_match_roles.csv", "python -m src.features.interaction_features"),
    "GCN passing-link model": (GNN_DIR / "t3" / "season_pair_scores.csv",
                               "python -m src.models.gnn.train_compatibility && python -m src.models.gnn.inference"),
    "Role-aware compatibility": (COMPAT_DIR / "season_compatibility.csv",
                                 "python -m src.models.compatibility.train_role_compat"),
    "Neural xG model": (XG_DIR / "xg_mlp.pt", "python -m src.models.xg.train_xg"),
}


def missing_artifacts():
    return {k: cmd for k, (path, cmd) in REQUIRED.items() if not path.exists()}


@st.cache_data(show_spinner=False)
def csv(name):
    return pd.read_csv(PROCESSED_DIR / name, low_memory=False)


@st.cache_data(show_spinner=False)
def artifact_csv(path_str):
    return pd.read_csv(path_str, low_memory=False)


@st.cache_data(show_spinner=False)
def artifact_json(path_str):
    with open(path_str, "r", encoding="utf-8") as f:
        return json.load(f)


def gnn(tag, name):
    p = GNN_DIR / tag / name
    return (artifact_json(str(p)) if name.endswith(".json") else artifact_csv(str(p))) if p.exists() else None


def compat(name):
    p = COMPAT_DIR / name
    return (artifact_json(str(p)) if name.endswith(".json") else artifact_csv(str(p))) if p.exists() else None


def xg(name):
    p = XG_DIR / name
    return (artifact_json(str(p)) if name.endswith(".json") else artifact_csv(str(p))) if p.exists() else None


@st.cache_resource(show_spinner="Loading interaction data ...")
def interaction_data():
    from src.models.compatibility.data import InteractionData
    return InteractionData()


@st.cache_data(show_spinner=False)
def season_profiles():
    d = interaction_data()
    return d.profiles(d.matches["match_id"].tolist())


@st.cache_resource(show_spinner=False)
def xg_predictor():
    from src.models.xg.xg_model import XGPredictor
    return XGPredictor(XG_DIR)


@st.cache_data(show_spinner=False)
def match_options():
    m = csv("matches.csv").sort_values(["match_date", "match_id"])
    m["label"] = (m["match_date"].astype(str) + "  ·  " + m["home_team"] + " " + m["home_score"].astype(str)
                  + "–" + m["away_score"].astype(str) + " " + m["away_team"])
    return m


def teams():
    t = sorted(csv("appearances.csv")["team"].unique())
    return [PRIMARY_TEAM] + [x for x in t if x != PRIMARY_TEAM]
