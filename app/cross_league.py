"""
Cached readers for the cross-league artifacts (Premier League, La Liga, Serie A, Ligue 1 2015/16).

These pages do not depend on the sidebar's event-dataset switch: they always use the four leagues.
Artifacts come from
    python -m src.features.actions
    python -m src.models.value.xt
    python -m src.models.scouting.fingerprint
    python -m src.data.data_quality
"""

import json

import numpy as np
import pandas as pd
import streamlit as st

from src.config import PROJECT_ROOT
from src.viz.pitch import SERIES

VALUE = PROJECT_ROOT / "artifacts" / "cross_league" / "value"
SCOUT = PROJECT_ROOT / "artifacts" / "cross_league" / "scouting"
QUALITY = PROJECT_ROOT / "artifacts" / "data_quality" / "report.json"

LEAGUES = ["Premier League", "La Liga", "Serie A", "Ligue 1"]
LEAGUE_COLOR = dict(zip(LEAGUES, SERIES[:4]))
LEAGUE_SHORT = {"Premier League": "ENG", "La Liga": "ESP", "Serie A": "ITA", "Ligue 1": "FRA"}
GROUP_LABEL = {"ATT": "attackers", "MID": "midfielders", "DEF": "defenders", "GK": "goalkeepers"}
CONTEXT = "Premier League · La Liga · Serie A · Ligue 1 · 2015/16"
BUILD = ("python -m src.features.actions; python -m src.models.value.xt; "
         "python -m src.models.scouting.fingerprint; python -m src.data.data_quality")

FILES = [VALUE / "player_ratings.csv", VALUE / "xt_grids.json", VALUE / "validation.json",
         VALUE / "team_profiles.csv", VALUE / "team_zones.parquet", VALUE / "top_actions.parquet",
         SCOUT / "profiles.parquet", SCOUT / "reid.json", SCOUT / "team_style.csv", SCOUT / "team_pca.json"]


def ready():
    return all(p.exists() for p in FILES)


def missing_note():
    st.info(f"The four-league artifacts are not built yet. Run, from the project root:\n\n`{BUILD}`",
            icon=":material/build:")


def _json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def grids():
    return _json(VALUE / "xt_grids.json")


@st.cache_data(show_spinner=False)
def validation():
    return _json(VALUE / "validation.json")


@st.cache_data(show_spinner=False)
def reid():
    return _json(SCOUT / "reid.json")


@st.cache_data(show_spinner=False)
def team_pca():
    return _json(SCOUT / "team_pca.json")


@st.cache_data(show_spinner=False)
def quality():
    return _json(QUALITY) if QUALITY.exists() else None


@st.cache_data(show_spinner=False)
def ratings():
    return pd.read_csv(VALUE / "player_ratings.csv")


@st.cache_data(show_spinner=False)
def team_profiles():
    return pd.read_csv(VALUE / "team_profiles.csv")


@st.cache_data(show_spinner=False)
def team_zones():
    return pd.read_parquet(VALUE / "team_zones.parquet")


@st.cache_data(show_spinner=False)
def top_actions():
    return pd.read_parquet(VALUE / "top_actions.parquet")


@st.cache_data(show_spinner=False)
def team_style():
    return pd.read_csv(SCOUT / "team_style.csv")


@st.cache_data(show_spinner=False)
def players():
    """One row per player-league with >= 900 minutes: fingerprint (z_ columns) + value ratings."""
    prof = pd.read_parquet(SCOUT / "profiles.parquet")
    rat = ratings()
    keep = [c for c in rat.columns if c.endswith("_p90") or c.endswith("_pct") or c in ("pass_completion",)]
    rat = rat[["league_key", "player_id"] + keep].rename(columns={"pass_completion": "pass_completion_rating"})
    dup = [c for c in keep if c in prof.columns]
    df = prof.drop(columns=dup).merge(rat, on=["league_key", "player_id"], how="left")
    df["display_name"] = df["display_name"].fillna(df["player_id"].astype(str))
    df["label"] = (df["display_name"] + " · " + df["team"].fillna("?") + " (" + df["league"].map(LEAGUE_SHORT) + ")")
    df["end_product_p90"] = df["npxg_p90"] + df["xa_p90"]
    df["ball_winning_p90"] = df["interceptions_p90"] + df["recoveries_p90"]
    return df.reset_index(drop=True)


def zcols(df):
    return [c for c in df.columns if c.startswith("z_")]


def similar(df, row_idx, n=10, same_group=True, other_leagues=False, exclude_team=True):
    """Cosine similarity of fingerprints (each feature group weighted equally)."""
    z = df[zcols(df)].to_numpy(float)
    z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    sim = z @ z[row_idx]
    me = df.iloc[row_idx]
    mask = np.ones(len(df), bool)
    mask[row_idx] = False
    mask &= (df["player_id"] != me["player_id"]).to_numpy()
    if same_group:
        mask &= (df["group"] == me["group"]).to_numpy()
    if other_leagues:
        mask &= (df["league"] != me["league"]).to_numpy()
    if exclude_team:
        mask &= (df["team"] != me["team"]).to_numpy()
    out = df[mask].assign(similarity=sim[mask])
    return out.sort_values("similarity", ascending=False).head(n)


# ---------------------------------------------------------------- match level
MATCHES = PROJECT_ROOT / "artifacts" / "cross_league" / "matches"
TIMELINE_FILES = ["threat.parquet", "shots.parquet", "goals.parquet", "meta.parquet"]


def timeline_ready():
    return all((MATCHES / f).exists() for f in TIMELINE_FILES)


def timeline(name):
    """One of the match-timeline tables (threat, shots, goals, meta) from src.features.match_timeline.
    Cached by file modification time, so a rebuilt artifact is picked up without restarting the server."""
    return _timeline(name, (MATCHES / f"{name}.parquet").stat().st_mtime)


@st.cache_data(show_spinner=False)
def _timeline(name, mtime):
    df = pd.read_parquet(MATCHES / f"{name}.parquet")
    if name == "meta":
        from src.data.multi_league import LEAGUE_NAMES
        df["league"] = df["league_key"].map(LEAGUE_NAMES)
        df = df.sort_values("match_date").reset_index(drop=True)
    return df


@st.cache_data(show_spinner=False)
def team_similarity(league_key, team):
    """Cosine similarity of every team's season style (the 17 League DNA measures) to one team."""
    ts = team_style()
    feats = list(team_pca()["labels"])
    z = ((ts[feats] - ts[feats].mean()) / ts[feats].std()).to_numpy(float)
    z = z / np.clip(np.linalg.norm(z, axis=1, keepdims=True), 1e-12, None)
    me = np.flatnonzero(((ts["league_key"] == league_key) & (ts["team"] == team)).to_numpy())
    if not len(me):
        return pd.DataFrame(columns=["league_key", "team", "team_sim"])
    return ts[["league_key", "team"]].assign(team_sim=z @ z[me[0]])


@st.cache_data(show_spinner=False)
def pair_threat():
    p = VALUE / "pair_threat.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def player_spots():
    p = VALUE / "player_spots.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def player_matches():
    p = SCOUT / "player_matches.parquet"
    return pd.read_parquet(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def roles():
    p = SCOUT / "roles.json"
    return _json(p) if p.exists() else None


@st.cache_data(show_spinner=False)
def role_probs():
    p = SCOUT / "role_probs.parquet"
    return pd.read_parquet(p) if p.exists() else None


def game_state():
    """Score-effects summary from src.features.game_state (None if not built)."""
    p = MATCHES / "game_state.json"
    return _cached_json(str(p), p.stat().st_mtime) if p.exists() else None


def game_state_table():
    p = MATCHES / "game_state.parquet"
    return _cached_parquet(str(p), p.stat().st_mtime) if p.exists() else None


@st.cache_data(show_spinner=False)
def _cached_json(path, mtime):
    return _json(path)


@st.cache_data(show_spinner=False)
def _cached_parquet(path, mtime):
    return pd.read_parquet(path)


def shot_summary():
    """Non-penalty shooting per player and league: shots, npxG, goals, share inside the box."""
    return _shot_summary((MATCHES / "shots.parquet").stat().st_mtime)


@st.cache_data(show_spinner=False)
def _shot_summary(mtime):
    s = timeline("shots")
    s = s[~s["penalty"].astype(bool)].copy()
    s["league_key"] = s["match_id"].map(timeline("meta").set_index("match_id")["league_key"])
    s["in_box"] = (s["x"] >= 102) & s["y"].between(18, 62)
    return s.groupby(["league_key", "player_id"], as_index=False).agg(
        np_shots=("xg", "size"), npxg=("xg", "sum"), np_goals=("goal", "sum"), in_box=("in_box", "mean"))


def expected_points():
    """Summary of src.models.value.expected_points (None if not built)."""
    p = VALUE / "expected_points.json"
    return _cached_json(str(p), p.stat().st_mtime) if p.exists() else None


def expected_points_table():
    """Per match and team: points, xG for/against, outcome probabilities and xPts."""
    p = VALUE / "expected_points.parquet"
    return _cached_parquet(str(p), p.stat().st_mtime) if p.exists() else None


def origin_profile():
    """xG per match created and conceded by how the possession began, for every team (80)."""
    return _origin_profile((MATCHES / "shots.parquet").stat().st_mtime)


@st.cache_data(show_spinner=False)
def _origin_profile(mtime):
    from views.opponent import ORIGINS, origin
    s, meta = timeline("shots").copy(), timeline("meta").set_index("match_id")
    s["origin"] = origin(s)
    s["league_key"] = s["match_id"].map(meta["league_key"])
    home, away = s["match_id"].map(meta["home_team"]), s["match_id"].map(meta["away_team"])
    s["conceding"] = np.where(s["team"] == home, away, home)
    games = pd.concat([meta[["league_key", "home_team"]].set_axis(["league_key", "team"], axis=1),
                       meta[["league_key", "away_team"]].set_axis(["league_key", "team"], axis=1)]) \
        .groupby(["league_key", "team"]).size().rename("matches")
    f = s.groupby(["league_key", "team", "origin"])["xg"].sum().rename("xg_for")
    a = s.groupby(["league_key", "conceding", "origin"])["xg"].sum().rename("xg_against")
    a.index = a.index.set_names(["league_key", "team", "origin"])
    out = pd.concat([f, a], axis=1).fillna(0.0).reset_index()
    full = games.reset_index().merge(pd.DataFrame({"origin": ORIGINS}), how="cross")
    out = full.merge(out, on=["league_key", "team", "origin"], how="left").fillna({"xg_for": 0.0, "xg_against": 0.0})
    out["xg_for_pm"] = out["xg_for"] / out["matches"]
    out["xg_against_pm"] = out["xg_against"] / out["matches"]
    return out


def player_map():
    """2-D t-SNE map of the fingerprints (src.models.scouting.embedding): (table, summary) or (None, None)."""
    p, j = SCOUT / "player_map.parquet", SCOUT / "player_map.json"
    if not (p.exists() and j.exists()):
        return None, None
    return _cached_parquet(str(p), p.stat().st_mtime), _cached_json(str(j), j.stat().st_mtime)


def regains():
    """(zones, teams, summary) from src.features.regains, or (None, None, None)."""
    z, t, j = VALUE / "regains.parquet", VALUE / "regains_teams.csv", VALUE / "regains.json"
    if not (z.exists() and t.exists() and j.exists()):
        return None, None, None
    return (_cached_parquet(str(z), z.stat().st_mtime), _cached_csv(str(t), t.stat().st_mtime),
            _cached_json(str(j), j.stat().st_mtime))


@st.cache_data(show_spinner=False)
def _cached_csv(path, mtime):
    return pd.read_csv(path)


def season_sim():
    """(position probabilities, per-team summary, json) from src.models.value.season_sim, or Nones."""
    z, t, j = VALUE / "season_sim.parquet", VALUE / "season_sim_teams.csv", VALUE / "season_sim.json"
    if not (z.exists() and t.exists() and j.exists()):
        return None, None, None
    return (_cached_parquet(str(z), z.stat().st_mtime), _cached_csv(str(t), t.stat().st_mtime),
            _cached_json(str(j), j.stat().st_mtime))
