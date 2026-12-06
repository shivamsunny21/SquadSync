"""
SquadSync — Football Deep Learning Intelligence (Streamlit dashboard)

    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / "app")):
    if p not in sys.path:
        sys.path.insert(0, p)

import streamlit as st  # noqa: E402

st.set_page_config(page_title="SquadSync — Football Deep Learning Intelligence", page_icon="⚽",
                   layout="wide", initial_sidebar_state="expanded")

import data_access as da  # noqa: E402
import ui  # noqa: E402
from views import chemistry, compatibility, formation, overview, xg  # noqa: E402

ui.inject_css()

with st.sidebar:
    st.markdown("## ⚽ SquadSync")
    st.caption("Football Tactical Intelligence & Decision Support")
    mode = st.segmented_control("View mode", ["Fan", "Coach / Analyst"], default="Coach / Analyst",
                                help="Fan mode adds plain-language explanations; Coach mode shows full technical detail.")
    ctx = {"coach": mode != "Fan"}
    st.divider()
    st.markdown("**Data**")
    st.caption("StatsBomb Open Data · 1. Bundesliga 2023/24 — all 34 Bayer Leverkusen matches (both teams' events). "
               "xG model additionally trained on 1,865 matches of open men's competitions.")
    st.caption("No live scores, fixtures or synthetic data are shown. Every number is computed from these files.")
    missing = da.missing_artifacts()
    if missing:
        st.error("Missing artifacts:\n\n" + "\n".join(f"- **{k}**: `{v}`" for k, v in missing.items()))
    else:
        st.success("All models and tables loaded", icon="✅")
    st.divider()
    st.caption("Data provided by StatsBomb (open data licence: non-commercial, attribution required).")

if missing:
    st.title("SquadSync — Football Deep Learning Intelligence")
    st.warning("Some artifacts are missing. Run the commands listed in the sidebar (see README → Reproduce).")
    st.stop()

tabs = st.tabs(["🏟️ Overview", "🧬 Player Compatibility GNN", "🕸️ Team Chemistry",
                "🎯 Neural xG Prediction", "📐 Formation Intelligence"])
with tabs[0]:
    overview.render(ctx)
with tabs[1]:
    compatibility.render(ctx)
with tabs[2]:
    chemistry.render(ctx)
with tabs[3]:
    xg.render(ctx)
with tabs[4]:
    formation.render(ctx)
