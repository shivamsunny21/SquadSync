"""Data quality: what was checked in the four-league event data, and what failed."""

import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import INK, style_figure

SHORT = {"epl_2015_16": "Premier League", "laliga_2015_16": "La Liga", "seriea_2015_16": "Serie A",
         "ligue1_2015_16": "Ligue 1"}


def check_matrix(rep):
    names = [c["check"] for c in rep["datasets"][0]["checks"]]
    cols = [SHORT.get(d["dataset"], d["dataset"]) for d in rep["datasets"]]
    z, text = [], []
    for i, _ in enumerate(names):
        z.append([1 if d["checks"][i]["status"] == "pass" else 0 for d in rep["datasets"]])
        text.append([("✓ " if d["checks"][i]["status"] == "pass" else "✗ ") + f"{d['checks'][i]['value']:,}"
                     if isinstance(d["checks"][i]["value"], int) else str(d["checks"][i]["value"])
                     for d in rep["datasets"]])
    fig = go.Figure(go.Heatmap(z=z, x=cols, y=names, text=text, texttemplate="%{text}", showscale=False, xgap=3,
                               ygap=3, colorscale=[[0, "rgba(220,60,61,0.55)"], [1, "rgba(10,172,35,0.30)"]],
                               zmin=0, zmax=1, textfont=dict(color=INK, size=12),
                               hovertemplate="%{y}<br>%{x}: %{text}<extra></extra>"))
    fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(side="top"))
    return style_figure(fig, 30 * len(names) + 80)


def render(ctx):
    title, q = "Data quality", "Can the data behind every number be trusted?"
    rep = cl.quality()
    if rep is None:
        ui.page_header(title, q)
        st.info("Run `python -m src.data.data_quality` to build the report.")
        return
    ui.page_header(title, q, context=[cl.CONTEXT, f"report generated {rep['generated_at_utc'][:10]}"], tag_keys=("sb",))
    ui.plain(ctx, "Before trusting any number, we check the data against itself: do the goals in the event data add up "
                  "to the official score? Is every fixture there? Never more than 11 players on the pitch? Green means "
                  "the check passed; every red one is explained below.")
    cross = rep.get("cross_league", {})
    checks = [c for d in rep["datasets"] for c in d["checks"]]
    passed = sum(c["status"] == "pass" for c in checks)
    ui.kpis([
        dict(label="Matches", value=f"{cross.get('matches', sum(d['summary']['matches'] for d in rep['datasets'])):,}"),
        dict(label="Events", value=f"{cross.get('events', 0) / 1e6:.2f} M"),
        dict(label="Players", value=f"{cross.get('players', 0):,}"),
        dict(label="Checks passed", value=f"{passed} / {len(checks)}"),
        dict(label="Players in two leagues", value=f"{cross.get('players_in_two_leagues', 0)}",
             help="Appeared for teams in two of these leagues in the same season (e.g. January transfers)."),
    ])
    with ui.panel(f"{passed} of {len(checks)} checks pass; every failure is explained below",
                  "Each check compares two independent records of the same fact (e.g. goals counted from the events "
                  "vs the official score) or tests a rule the data must obey. Green = pass, red = fail.",
                  key="dq_matrix"):
        st.plotly_chart(check_matrix(rep), key="dq_matrix_fig")
    fails = [(SHORT.get(d["dataset"], d["dataset"]), c) for d in rep["datasets"] for c in d["checks"]
             if c["status"] == "fail"]
    with ui.panel("What the failures are", "Found by the checks and documented, not hidden.", key="dq_fail"):
        ui.evidence([
            "<b>Ligue 1 — 3 fixtures missing, 6 teams with 37 matches:</b> StatsBomb released 377 of the 380 matches "
            "(Bastia v Gazélec Ajaccio, Saint-Étienne v Paris Saint-Germain, Troyes v Bordeaux).",
            "<b>More than 11 players on the pitch:</b> StatsBomb lineups sometimes show an injured player coming back "
            "on at the minute his substitute enters. The surplus stint is kept as published; a cleaning rule is "
            "planned for the next rebuild of all four leagues.",
            "<b>Fixed during this check:</b> in 20 Ligue 1 team-matches StatsBomb spells Marseille and Caen "
            "differently in the events than in the match file; team names are now unified by team ID, after which "
            "every event-goal count matches the official score."])
        for lg, c in fails:
            with st.expander(f"{lg} — {c['check']}: {c['value']} (expected {c['expected']})"):
                for d in c.get("detail", []):
                    st.markdown(f"- {ui.esc(str(d))}")
    with ui.panel("Coverage by league", key="dq_cov"):
        rows = [{"League": SHORT.get(d["dataset"]), "Matches": d["summary"]["matches"], "Teams": d["summary"]["teams"],
                 "Players": d["summary"]["players"], "Events": d["summary"]["events"],
                 "Passes": d["summary"]["passes"], "Pass completion": d["summary"]["pass_completion"],
                 "Shots": d["summary"]["shots"], "Goals": d["summary"]["event_goals"]} for d in rep["datasets"]]
        st.dataframe(rows, hide_index=True, column_config={
            "Pass completion": st.column_config.NumberColumn(format="percent"),
            **{c: st.column_config.NumberColumn(format="localized") for c in ("Events", "Passes", "Shots", "Goals")}})
    mv = cross.get("players_in_two_leagues_examples", [])
    if mv:
        with ui.panel(f"{cross['players_in_two_leagues']} players changed league during the season",
                      "Their main team in each league and minutes played (the 15 with the most minutes in both).",
                      key="dq_movers"):
            st.dataframe([{"Player": m["player"], **{SHORT[k]: (f"{m['stints'][k]['team']} ({m['stints'][k]['minutes']:,} min)"
                                                                if k in m["stints"] else "—") for k in SHORT}}
                          for m in mv], hide_index=True)
    st.caption("Raw counts: `docs/DATA_QUALITY.md` · machine-readable: `artifacts/data_quality/report.json`.")
