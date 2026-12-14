"""
SquadSync — Football Tactical Intelligence (Streamlit dashboard)

    streamlit run app/streamlit_app.py

Multipage app (st.navigation). The sidebar's dataset switch sets
SQUADSYNC_DATASET and reloads the project modules so that every path in
src.config points at the chosen dataset; all caches are keyed by path or
dataset name. Designed for one local user: two browser sessions on different
datasets would keep reloading each other's modules.
"""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "app")):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SquadSync · Football Tactical Intelligence", page_icon=":material/sports_soccer:",
                   layout="wide", initial_sidebar_state="auto")   # open on desktop, closed on phones

PROJECT_MODULES = ("src", "data_access", "views")


def _purge_project_modules():
    for name in list(sys.modules):
        if name.split(".")[0] in PROJECT_MODULES:
            del sys.modules[name]


def _resolve_dataset():
    """Dataset for this run: the sidebar choice, else the launch environment, else the Premier League."""
    from src.config import DATASETS, DEFAULT_DATASET, dataset_dirs

    def ready(d):
        proc, art, _ = dataset_dirs(d)
        return (proc / "passes.csv").exists() and (art / "compatibility" / "season_compatibility.csv").exists()

    available = [d for d in DATASETS if ready(d)] or [DEFAULT_DATASET]
    if "dataset" not in st.session_state or st.session_state["dataset"] not in available:
        launch = os.environ.setdefault("SQUADSYNC_DASHBOARD_LAUNCH", os.environ.get("SQUADSYNC_DATASET", ""))
        st.session_state["dataset"] = (launch if launch in available
                                       else "epl_2015_16" if "epl_2015_16" in available else available[0])
    return st.session_state["dataset"], available


wanted, AVAILABLE = _resolve_dataset()
if os.environ.get("SQUADSYNC_DATASET") != wanted or getattr(sys.modules.get("src.config"), "DATASET", None) != wanted:
    os.environ["SQUADSYNC_DATASET"] = wanted
    _purge_project_modules()

import data_access as da  # noqa: E402
import ui  # noqa: E402
from views import (chemistry, compatibility, current_season, data_quality, formation, league_dna,  # noqa: E402
                   club_seasons, learn, match, opponent, overview, player_profile, recruit, replication, scout,
                   team_style, threat, universe, xg, xpts)

ui.inject_css()
ASSETS = ROOT / "app" / "assets"
st.logo(str(ASSETS / "logo.svg"), icon_image=str(ASSETS / "logo_mark.svg"), size="large")

# Fan: the main pages in plain language. Analyst: every page, model and method. A link with ?mode=analyst opens
# straight in Analyst mode; otherwise a new visitor starts as a fan.
if "mode" not in st.session_state:
    st.session_state["mode"] = "Analyst" if str(st.query_params.get("mode", "")).lower() == "analyst" else "Fan"
with st.sidebar:
    st.segmented_control("View", ["Fan", "Analyst"], key="mode",
                         help="Fan: the main pages, explained in plain language. Analyst: every page, model and "
                              "method, without the explanations.")
    MODE = st.session_state.get("mode") or "Fan"
    FAN = MODE == "Fan"
    if not FAN:
        ui.side_label("Workspace")
        st.selectbox("Event dataset", AVAILABLE, key="dataset", format_func=lambda d: da.SHORT_LABEL.get(d, d),
                     help="StatsBomb open event data used by the squad, player and model pages. The League pages "
                          "always use football-data.co.uk Premier League results.")
    TEAMS = da.teams()
    team = st.selectbox("Your team" if FAN else "Focus team", TEAMS, key=f"team_{da.DATASET}",
                        help="Pages start with this team; pick it once here. Pages that compare two teams ask "
                             "for the second one.")
    ctx = {"coach": not FAN, "dataset": da.DATASET, "team": team}

missing = da.missing_artifacts()


def page(fn, title, icon, url, default=False):
    return st.Page(lambda: fn(ctx), title=title, icon=icon, url_path=url, default=default)


def fan_pages():
    """A short menu for fans: what is happening now, the matches and players to explore, and the glossary."""
    return {
        "Start": [page(overview.render, "Home", ":material/space_dashboard:", "home", default=True)],
        "Premier League now": [
            page(current_season.render, "Table & title race 2026/27", ":material/leaderboard:", "league"),
            page(club_seasons.render, "Club history 2015–2027", ":material/timeline:", "seasons"),
        ],
        "Relive 2015/16": [
            page(match.render, "Match centre", ":material/stadium:", "match"),
            page(scout.render, "Find a player", ":material/person_search:", "scout"),
            page(recruit.render, "Replace a player", ":material/swap_horiz:", "recruit"),
            page(universe.render, "Player universe", ":material/bubble_chart:", "player-map"),
            page(xpts.render, "Lucky or good?", ":material/casino:", "xpts"),
        ],
        "Learn": [page(learn.render, "Learn the numbers", ":material/school:", "learn")],
    }


pages = {
    "Overview": [page(overview.render, "Home", ":material/space_dashboard:", "home", default=True)],
    "Squad": [
        page(player_profile.render, "Player profile", ":material/person:", "player"),
        page(compatibility.render, "Player compatibility", ":material/handshake:", "compatibility"),
        page(chemistry.render, "Team chemistry", ":material/hub:", "chemistry"),
        page(formation.render, "Formation engine", ":material/grid_view:", "formation"),
    ],
    "Teams & shots": [
        page(team_style.render, "Team style comparison", ":material/compare_arrows:", "team-style"),
        page(xg.render, "Expected goals (xG)", ":material/sports_soccer:", "xg"),
    ],
    "Four leagues · players": [
        page(scout.render, "Scout", ":material/person_search:", "scout"),
        page(recruit.render, "Replace a player", ":material/swap_horiz:", "recruit"),
        page(universe.render, "Player universe", ":material/bubble_chart:", "player-map"),
    ],
    "Four leagues · teams & matches": [
        page(threat.render, "Expected threat (xT)", ":material/bolt:", "threat"),
        page(match.render, "Match centre", ":material/stadium:", "match"),
        page(opponent.render, "Opposition report", ":material/assignment:", "opponent"),
        page(xpts.render, "Expected points", ":material/casino:", "xpts"),
        page(league_dna.render, "League DNA", ":material/scatter_plot:", "league-dna"),
    ],
    "Premier League · recent": [
        page(current_season.render, "Premier League 2026/27", ":material/leaderboard:", "league"),
        page(club_seasons.render, "Club seasons 2015–2027", ":material/timeline:", "seasons"),
    ],
    "Research": [page(replication.render, "Replication study", ":material/science:", "replication"),
                 page(data_quality.render, "Data quality", ":material/fact_check:", "data-quality"),
                 page(learn.render, "Learn the numbers", ":material/school:", "learn")],
}
if FAN:
    pages = fan_pages()
nav = st.navigation(pages, position="sidebar", expanded=True)   # show every page of the mode, none behind "View more"
ctx["pages"] = {p.url_path: p for section in pages.values() for p in section}

with st.sidebar:
    st.divider()
    if missing and not FAN:
        st.error("Missing artifacts:\n\n" + "\n".join(f"- **{k}**: `{v}`" for k, v in missing.items()))
    elif not FAN:
        ui.side_status(f"All models loaded · {ui.esc(da.PRIMARY_LABEL)}")

# pages that do not read the selected event dataset (results data, or the four-league artifacts)
INDEPENDENT = {"league", "seasons", "learn", "replication", "scout", "recruit", "player-map", "threat", "match",
               "opponent", "xpts", "league-dna", "data-quality"}
if missing and nav.url_path not in INDEPENDENT:
    ui.hero("SquadSync", "Some artifacts for this dataset are missing. Run the commands listed in the sidebar "
                           "(README → Reproduce), or switch dataset.")
    st.stop()

nav.run()
ui.footer("SquadSync · UPES B.Tech CSE (AI/ML) major project · experimental decision support",
          "Event data: StatsBomb Open Data (non-commercial, attribution) · League results: football-data.co.uk "
          "(local use only) · no live scores, invented fixtures or synthetic data")
