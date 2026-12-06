import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.models.formation import engine as fe
from src.viz.pitch import BLUE, INK2, MUTED, formation_figure, style_figure


@st.cache_data(show_spinner=False)
def usage_for(dataset, team):
    return fe.observed_usage(da.csv("formations.csv"), da.csv("shots.csv"), team)


@st.cache_data(show_spinner="Checking squads ...")
def eligible_teams(dataset):
    """Teams with at least 11 players of >= 270 minutes (the engine needs a full XI)."""
    apps, profiles = da.csv("appearances.csv"), da.season_profiles(dataset)
    return [t for t in da.teams() if len(fe.build_squad(apps, profiles, t)) >= 11]


def render(ctx):
    ui.header("Formation engine", "Ranks five formations for a squad with transparent rules: player-role fit, "
              "tactical objective, opponent tendencies and observed usage, with a weight-sensitivity interval.",
              eyebrow=da.SHORT_LABEL.get(da.DATASET, da.DATASET))
    ui.tags("rule")
    st.caption("Transparent rule-based ranking — NOT a trained neural network. No legitimate supervised labels for "
               "'best formation' exist in this data, so none were invented.")
    ui.plain(ctx, "The engine places the best available player in every position of each formation, checks how well "
                  "the shape suits your game plan and the opponent's habits, and shows how confident it is.")

    c1, c2, c3 = st.columns([1.2, 1.2, 1.2])
    squads = eligible_teams(da.DATASET)
    team = c1.selectbox("Squad", squads, key="fm_team",
                        help="Teams with at least 11 players of ≥ 270 minutes in this dataset.")
    opp_options = ["(no opponent)"] + [t for t in da.teams() if t != team]
    pts = da.csv("team_match_stats.csv").groupby("team")["points"].mean().sort_values(ascending=False)
    strongest = next((t for t in pts.index if t != team), None)
    default_opp = opp_options.index(strongest) if strongest in opp_options else 0
    opponent = c2.selectbox("Opponent", opp_options, index=default_opp, key=f"fm_opp_{team}")
    objective = c3.selectbox("Tactical objective", list(fe.OBJECTIVES), key="fm_obj")

    profiles = da.season_profiles(da.DATASET)
    squad_all = fe.build_squad(da.csv("appearances.csv"), profiles, team)
    names = [p.player for p in squad_all]
    unavailable = st.multiselect("Unavailable players (injury / suspension what-if)", names, key=f"fm_out_{team}")
    squad = [p for p in squad_all if p.player not in unavailable]
    if len(squad) < 11:
        st.error("Fewer than 11 available players with ≥ 270 minutes.")
        return

    tend = fe.opponent_tendencies(da.csv("team_match_stats.csv"), opponent, team) if opponent != "(no opponent)" else None
    usage = usage_for(da.DATASET, team)
    ranking, res, rules = fe.rank_formations(squad, objective, tend, usage)

    table = pd.DataFrame([{
        "Rank": i + 1, "Formation": f, "Suitability": res[f]["score"],
        "Interval (5–95%)": f"{res[f]['score_interval'][0]:.1f} – {res[f]['score_interval'][1]:.1f}",
        "P(ranked 1st)": res[f]["p_top"], "Confidence": res[f]["confidence"]["level"],
        "Player-role fit": res[f]["components"]["player_role_fit"],
        "Objective": res[f]["components"]["objective_alignment"],
        "Opponent": res[f]["components"]["opponent_context"],
        "Observed usage": res[f]["components"]["observed_usage"]} for i, f in enumerate(ranking)])
    left, right = st.columns([1.25, 1])
    with left:
        st.dataframe(table, hide_index=True, column_config={
            "Suitability": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
            "P(ranked 1st)": st.column_config.NumberColumn(format="%.2f"),
            **{c: st.column_config.NumberColumn(format="%.2f") for c in
               ["Player-role fit", "Objective", "Opponent", "Observed usage"]}})
        st.caption(f"Weights: player-role fit {fe.WEIGHTS['player_role_fit']:.0%}, objective "
                   f"{fe.WEIGHTS['objective_alignment']:.0%}, opponent {fe.WEIGHTS['opponent_context']:.0%}, "
                   f"observed usage {fe.WEIGHTS['observed_usage']:.0%}. Intervals and P(ranked 1st) come from "
                   f"1,000 Dirichlet perturbations of these weights.")
    with right:
        fig = go.Figure(go.Bar(
            x=[res[f]["score"] for f in ranking], y=ranking, orientation="h",
            marker_color=[BLUE if i == 0 else MUTED for i in range(len(ranking))], marker_line_width=0, width=0.6,
            error_x=dict(type="data", symmetric=False,
                         array=[res[f]["score_interval"][1] - res[f]["score"] for f in ranking],
                         arrayminus=[res[f]["score"] - res[f]["score_interval"][0] for f in ranking], color=INK2,
                         thickness=1.5, width=4)))
        fig.update_layout(title="Suitability with weight-sensitivity interval", yaxis=dict(autorange="reversed"),
                          xaxis=dict(range=[40, 100]))
        st.plotly_chart(style_figure(fig, 320))

    pick = st.radio("Inspect formation", ranking, horizontal=True, key=f"fm_pick_{team}")
    r = res[pick]
    a, b = st.columns([1.35, 1])
    with a:
        st.plotly_chart(formation_figure(r["xi"], title=f"{team} · {pick} · best XI by player-role fit"))
    with b:
        st.markdown(f"**{pick} — suitability {r['score']:.1f}** · confidence **{r['confidence']['level']}**")
        st.markdown("Supporting evidence")
        ui.evidence(r["evidence"])
        st.markdown("Potential weaknesses")
        for w in r["weaknesses"]:
            ui.limitation(w)
        with st.expander("Confidence / uncertainty explanation", expanded=ctx["coach"]):
            for n in r["confidence"]["notes"]:
                st.markdown(f"- {n}")
        alts = [f for f in ranking if f != pick][:2]
        st.caption("Alternatives: " + " · ".join(f"{f} ({res[f]['score']:.1f})" for f in alts))

    st.markdown("#### Player-role fit")
    xi = pd.DataFrame(r["xi"])[["slot", "role", "player", "fit", "experience_fit", "profile_fit",
                                "natural_position", "minutes_in_position"]]
    st.dataframe(xi.rename(columns={"slot": "Slot", "role": "Role", "player": "Player", "fit": "Fit",
                                    "experience_fit": "Experience fit", "profile_fit": "Profile fit",
                                    "natural_position": "Closest StatsBomb position", "minutes_in_position": "Minutes there"}),
                 hide_index=True, column_config={
                     "Fit": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                     "Experience fit": st.column_config.NumberColumn(format="%.2f"),
                     "Profile fit": st.column_config.NumberColumn(format="%.2f"),
                     "Minutes there": st.column_config.NumberColumn(format="%.0f")})

    c, d = st.columns(2)
    with c:
        st.markdown("#### Opponent tendencies used")
        if tend is None:
            st.info("No opponent selected — opponent component neutral (0.5).")
        else:
            st.caption(f"{opponent}: percentiles among the other {len(da.teams()) - 1} teams "
                       f"({tend['_n_matches']} matches for {opponent} in this dataset).")
            labels = {"pass_share": "Pass share %", "ppda": "PPDA (lower = more pressing)",
                      "wide_final_third_share": "Wide final-third passes %", "counter_shots": "Counter-attack shots",
                      "long_pass_share": "Long-pass share %", "high_press_share": "Pressures in opp. half %",
                      "xg": "xG per match", "crosses": "Crosses", "defensive_line_height": "Defensive action height (x)"}
            st.dataframe(pd.DataFrame([{"Indicator": labels[k], "Value": v["value"], "Percentile": v["percentile"]}
                                       for k, v in tend.items() if not k.startswith("_")]), hide_index=True,
                         column_config={"Value": st.column_config.NumberColumn(format="%.2f"),
                                        "Percentile": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})
            if rules:
                ui.evidence([f"Rule triggered: {desc}" for desc, _ in rules])
            else:
                st.caption("No opponent rule triggered (no indicator outside the 35–65 % band).")
    with d:
        st.markdown("#### Observed formation usage")
        st.dataframe(pd.DataFrame([{"Family": f, "Minutes": u["minutes"], "Matches": u["matches"],
                                    "xG for /90": u["xg_for_p90"], "xG against /90": u["xg_against_p90"]}
                                   for f, u in usage.items()]), hide_index=True,
                     column_config={"Minutes": st.column_config.NumberColumn(format="%.0f"),
                                    **{c: st.column_config.NumberColumn(format="%.2f")
                                       for c in ["xG for /90", "xG against /90"]}})
        st.caption("StatsBomb formation codes mapped to the closest candidate family (e.g. 3-4-2-1 → 3-4-3). "
                   "Descriptive only: minutes in a formation are confounded with opponent, score and game state.")
        props = fe.PROPS.round(2).reset_index().rename(columns={"index": "Formation"})
        with st.expander("Structural properties derived from formation slots"):
            st.dataframe(props, hide_index=True)
    ui.limitation("Rankings combine expert-defined rules with real squad data. They support discussion, they do not "
                  "predict match outcomes. Observed usage is itself an input, so a team's own formation ranking high "
                  "is partly circular." + ("" if da.is_full_season() else " Opponent profiles come from one or two "
                                           f"matches, all against {da.PRIMARY_TEAM}."))
