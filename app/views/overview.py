import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import BLUE, INK2, ORANGE, style_figure


def _within(strat, target, method):
    return strat["targets"][target]["methods"].get(method) if strat else None


def render(ctx):
    full = da.is_full_season()
    focus = da.PRIMARY_TEAM
    ui.header("SquadSync — football tactical intelligence",
              "Graph models, neural and gradient-boosted xG, pair synergy and transparent decision support on real "
              "event data — every number is computed from the files listed in the sidebar.",
              eyebrow=f"{da.SHORT_LABEL.get(da.DATASET, da.DATASET)} · focus team {focus}")

    ts = da.csv("team_match_stats.csv")
    team = ts[ts["team"] == focus].sort_values("match_date")
    man = da.manifest()
    rows = man.get("rows", {})
    w, d, lo = (int((team["points"] == p).sum()) for p in (3, 1, 0))

    c = st.columns(6)
    c[0].metric("Matches", f"{ts['match_id'].nunique():,}",
                help="Full league season" if full else "Single-team release: every match of the focus team")
    c[1].metric("Record (W-D-L)", f"{w}-{d}-{lo}", help=f"{focus}: wins-draws-losses")
    c[2].metric("Goals for / against", f"{int(team['goals_for'].sum())} / {int(team['goals_against'].sum())}")
    c[3].metric("xG for / against", f"{team['xg'].sum():.1f} / {team['xg_against'].sum():.1f}",
                help="StatsBomb xG (reference model) summed over the season.")
    c[4].metric("Passes analysed", f"{rows.get('passes.csv', 0):,}")
    c[5].metric("xG training shots", f"{rows.get('xg_pool_shots.csv', 0):,}",
                help="Open men's competitions in StatsBomb data, excluding the competition being analysed.")

    ui.plain(ctx, "SquadSync turns raw match events (every pass, shot and tackle) into explainable insights: who "
                  "fits with whom, how a team's passing structure depends on key players, how likely a shot was to be "
                  "scored, which formation suits the squad, and how the current Premier League season may end.")

    st.markdown("#### What is in the dashboard")
    strat, xm, syn, dc = da.compat("stratified_metrics.json"), da.xg("metrics.json"), da.compat("synergy_metrics.json"), \
        da.match_outcome("metrics.json")
    cols = st.columns(4)
    with cols[0]:
        num = None
        r = _within(strat, "defence", "rgcn_defence")
        if r:
            num = f"{r['within_graph_auc']:.3f} within-team AUC"
        ui.card("Player compatibility", "Role-aware pair score, relational GNN and pair synergy, evaluated on later "
                "matches within each team (defensive co-involvement shown).", ("gnn", "rule"), num)
    with cols[1]:
        ui.card("Team chemistry", "Weighted passing graphs, centrality, strong / weak / underused links and "
                "structural player-removal simulations.", ("graph",))
    with cols[2]:
        num = None
        if xm:
            ext = xm["results"]["ext"]
            best = max((k for k in ext if k != "statsbomb_xg_reference"), key=lambda k: ext[k]["roc_auc"])
            num = f"{ext[best]['roc_auc']:.3f} AUC on unseen season"
        ui.card("Expected goals", "MLP and gradient boosting on pre-shot features (incl. freeze frames) vs logistic "
                "regression; StatsBomb xG as reference only.", ("nn", "ml"), num)
    with cols[3]:
        num = None
        if dc:
            o = dc["test"]["overall"]
            num = f"RPS {o['dixon_coles']['rps']:.3f} vs market {o['market_average_odds']['rps']:.3f}"
        ui.card("Premier League 2026/27", "Dixon-Coles ratings, a rolling-forecast evaluation against bookmaker odds "
                "and a simulation of the remaining round-robin.", ("stat", "fd"), num)

    st.markdown(f"#### {focus}: season timeline")
    fig = go.Figure()
    res = team["points"].map({3: "W", 1: "D", 0: "L"})
    custom = team[["opponent", "goals_for", "goals_against", "venue"]].assign(res=res, xga=team["xg_against"]).to_numpy()
    fig.add_bar(x=team["match_date"], y=team["xg"], name="xG for", marker_color=BLUE, customdata=custom,
                hovertemplate="%{x}<br>%{customdata[4]} vs %{customdata[0]} (%{customdata[3]}) "
                              "%{customdata[1]}–%{customdata[2]}<br>xG for %{y:.2f}<extra></extra>")
    fig.add_bar(x=team["match_date"], y=-team["xg_against"], name="xG against", marker_color=ORANGE,
                customdata=custom,
                hovertemplate="%{x}<br>%{customdata[4]} vs %{customdata[0]} (%{customdata[3]}) "
                              "%{customdata[1]}–%{customdata[2]}<br>xG against %{customdata[5]:.2f}<extra></extra>")
    fig.update_layout(barmode="relative", bargap=0.25, yaxis_title="xG (against drawn below zero)",
                      hovermode="closest")
    fig.update_traces(marker_line_width=0)
    st.plotly_chart(style_figure(fig, 330))
    st.caption("Bars: StatsBomb xG for (up) and against (down) per match. Hover shows result and score.")

    with st.expander("Match-by-match table", expanded=False):
        view = team[["match_date", "opponent", "venue", "goals_for", "goals_against", "xg", "xg_against",
                     "pass_share", "ppda", "high_press_share"]].rename(columns={
            "match_date": "Date", "opponent": "Opponent", "venue": "Venue", "goals_for": "GF", "goals_against": "GA",
            "xg": "xG", "xg_against": "xGA", "pass_share": "Pass share %", "ppda": "PPDA",
            "high_press_share": "High press %"})
        st.dataframe(view, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                           for c in ["xG", "xGA", "Pass share %", "PPDA", "High press %"]})

    st.markdown("#### Scope, evidence and limitations")
    a, b = st.columns(2)
    with a:
        ui.evidence([
            f"<b>Event data:</b> {ui.esc(da.PRIMARY_LABEL)}. Raw JSON cached locally under data/raw/.",
            "<b>Why 2015/16 for the Premier League?</b> It is the only full Premier League season in free event "
            "data. Current-season analysis on the League page uses match results (football-data.co.uk), which "
            "contain goals, shots and odds but no passes.",
            "<b>Splits:</b> every model is scored on matches it never saw — chronological for the graph models, "
            "grouped by match plus an unseen season for xG, and a week-by-week rolling forecast for Dixon-Coles.",
        ])
    with b:
        if full:
            ui.limitation("One season (2015/16) of one league. Player and team findings describe that season, not "
                          "current squads.")
        else:
            ui.limitation("A single-team release: the focus team is complete, but every opponent appears in only one "
                          "or two matches, so opponent profiles and pooled evaluations are biased. Switch to the "
                          "Premier League dataset for a full league.")
        ui.limitation("Event data records on-ball actions only. Off-ball runs are never measured; where needed they "
                      "are approximated by clearly labelled event-derived proxies.")
    st.markdown(f'<p style="color:{INK2};font-size:.8rem">Treat every model output as experimental decision '
                'support. Status labels and full methods are in docs/METHODOLOGY.md.</p>', unsafe_allow_html=True)
