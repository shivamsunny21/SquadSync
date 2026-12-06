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


TEND_LABEL = {"pass_share": "Pass share %", "ppda": "PPDA (lower = more pressing)",
              "wide_final_third_share": "Wide final-third passes %", "counter_shots": "Counter-attack shots",
              "long_pass_share": "Long-pass share %", "high_press_share": "Pressures in opp. half %",
              "xg": "xG per match", "crosses": "Crosses", "defensive_line_height": "Defensive action height (x)"}


def render(ctx):
    ui.page_header("Formation engine", "Which shape suits this squad — for this game plan and this opponent — and "
                   "how sure is the ranking?", ui.context(ctx), ("rule",))
    st.caption("Transparent rule-based ranking — NOT a trained neural network. No legitimate supervised labels for "
               "'best formation' exist in this data, so none were invented.")
    ui.plain(ctx, "The engine places the best available player in every position of each formation, checks how well "
                  "the shape suits your game plan and the opponent's habits, and shows how confident it is.")

    squads = eligible_teams(da.DATASET)
    focus = ui.focus_team(ctx)
    if focus not in squads:
        st.info(f"{focus} has fewer than 11 players with ≥ 270 minutes in this dataset, so the engine cannot build a "
                "full XI for them. Choose one of the eligible squads below.")
    with ui.toolbar("fm"):
        cols = st.columns([1, 1, 1, 1.7] if focus not in squads else [1, 1, 1.7])
        if focus in squads:
            team = focus
        else:
            team = cols[0].selectbox("Squad", squads, key="fm_team",
                                     help="Teams with at least 11 players of ≥ 270 minutes in this dataset.")
            cols = cols[1:]
        opp_options = ["(no opponent)"] + [t for t in da.teams() if t != team]
        pts = da.csv("team_match_stats.csv").groupby("team")["points"].mean().sort_values(ascending=False)
        strongest = next((t for t in pts.index if t != team), None)
        default_opp = opp_options.index(strongest) if strongest in opp_options else 0
        opponent = cols[0].selectbox("Opponent", opp_options, index=default_opp, key=f"fm_opp_{team}",
                                     help="Default: the strongest other team by points per match.")
        objective = cols[1].selectbox("Tactical objective", list(fe.OBJECTIVES), key="fm_obj")
        profiles = da.season_profiles(da.DATASET)
        squad_all = fe.build_squad(da.csv("appearances.csv"), profiles, team)
        names = [p.player for p in squad_all]
        unavailable = cols[2].multiselect("Unavailable players (injury / suspension what-if)", names,
                                          key=f"fm_out_{team}")
    squad = [p for p in squad_all if p.player not in unavailable]
    if len(squad) < 11:
        st.error("Fewer than 11 available players with ≥ 270 minutes.")
        return

    tend = fe.opponent_tendencies(da.csv("team_match_stats.csv"), opponent, team) if opponent != "(no opponent)" else None
    usage = usage_for(da.DATASET, team)
    ranking, res, rules = fe.rank_formations(squad, objective, tend, usage)
    first, second = res[ranking[0]], res[ranking[1]]
    overlap = [f for f in ranking[1:] if res[f]["score_interval"][1] >= first["score_interval"][0]]

    ui.takeaways([
        ("Recommended formation", ranking[0],
         f"Suitability {first['score']:.1f} (interval {first['score_interval'][0]:.1f}–{first['score_interval'][1]:.1f})"
         f" · {first['confidence']['level'].lower()} confidence"),
        ("How robust is the #1 spot?", f"First in {first['p_top']:.0%} of weightings",
         "1,000 random perturbations of the four component weights"),
        ("Runner-up", f"{ranking[1]} · {first['score'] - second['score']:.1f} behind",
         f"{len(overlap)} other formation{'s' if len(overlap) != 1 else ''} inside the leader's interval"
         if overlap else "No other interval overlaps the leader's"),
        ("Opponent rules triggered", f"{len(rules)}" if tend is not None else "No opponent",
         ui.esc(rules[0][0]) if rules else ("No indicator outside the 35–65 % band" if tend is not None
                                             else "Opponent component neutral (0.5)")),
    ], title=f"Key findings · {team}, {objective.lower()}" + (f" vs {opponent}" if tend is not None else ""))

    left, right = st.columns([1, 1.3])
    with left:
        title = (f"{ranking[0]} leads, but {len(overlap)} other shape{'s' if len(overlap) != 1 else ''} "
                 "within its uncertainty" if overlap else f"{ranking[0]} leads clearly")
        with ui.panel(title, "Suitability (0–100) with the 5–95 % range over weight perturbations; leader in blue.",
                      key="fm_bar"):
            fig = go.Figure(go.Bar(
                x=[res[f]["score"] for f in ranking], y=ranking, orientation="h",
                marker_color=[BLUE if i == 0 else MUTED for i in range(len(ranking))], marker_line_width=0, width=0.6,
                error_x=dict(type="data", symmetric=False,
                             array=[res[f]["score_interval"][1] - res[f]["score"] for f in ranking],
                             arrayminus=[res[f]["score"] - res[f]["score_interval"][0] for f in ranking], color=INK2,
                             thickness=1.5, width=4)))
            fig.update_layout(yaxis=dict(autorange="reversed"), xaxis=dict(range=[40, 100], title="Suitability"))
            st.plotly_chart(style_figure(fig, 300))
    with right:
        with ui.panel("What each score is made of",
                      f"Weights: player-role fit {fe.WEIGHTS['player_role_fit']:.0%}, objective "
                      f"{fe.WEIGHTS['objective_alignment']:.0%}, opponent {fe.WEIGHTS['opponent_context']:.0%}, "
                      f"observed usage {fe.WEIGHTS['observed_usage']:.0%}.", key="fm_table"):
            table = pd.DataFrame([{
                "Rank": i + 1, "Formation": f, "Suitability": res[f]["score"],
                "Interval (5–95%)": f"{res[f]['score_interval'][0]:.1f} – {res[f]['score_interval'][1]:.1f}",
                "P(ranked 1st)": res[f]["p_top"], "Confidence": res[f]["confidence"]["level"],
                "Player-role fit": res[f]["components"]["player_role_fit"],
                "Objective": res[f]["components"]["objective_alignment"],
                "Opponent": res[f]["components"]["opponent_context"],
                "Observed usage": res[f]["components"]["observed_usage"]} for i, f in enumerate(ranking)])
            st.dataframe(table, hide_index=True, column_config={
                "Rank": st.column_config.NumberColumn(width=50),
                "Suitability": st.column_config.ProgressColumn(min_value=0, max_value=100, format="%.1f"),
                "P(ranked 1st)": st.column_config.NumberColumn(format="%.2f"),
                **{c: st.column_config.NumberColumn(format="%.2f") for c in
                   ["Player-role fit", "Objective", "Opponent", "Observed usage"]}})

    with ui.toolbar("fm_pick"):
        pick = st.radio("Inspect formation", ranking, horizontal=True, key=f"fm_pick_{team}")
    r = res[pick]
    weakest = min(r["xi"], key=lambda x: x["fit"])
    mean_fit = sum(x["fit"] for x in r["xi"]) / len(r["xi"])
    a, b = st.columns([1.35, 1])
    with a:
        with ui.panel(f"Best {ui.esc(team)} XI in {pick}: mean role fit {mean_fit:.2f}",
                      f"Weakest slot: {ui.esc(weakest['player'])} as {ui.esc(weakest['role'])} (fit "
                      f"{weakest['fit']:.2f}). Colour = player-role fit.", key="fm_xi"):
            st.plotly_chart(formation_figure(r["xi"]))
    with b:
        with ui.panel(f"{pick}: suitability {r['score']:.1f} · {r['confidence']['level'].lower()} confidence",
                      "Evidence for and against this shape, generated from the same inputs as the score.",
                      key="fm_why"):
            ui.evidence(r["evidence"])
            for w in r["weaknesses"]:
                ui.limitation(w)
            with ui.details("Why this confidence level?", icon=":material/help:", expanded=ctx["coach"]):
                for n in r["confidence"]["notes"]:
                    st.markdown(f"- {n}")
            alts = [f for f in ranking if f != pick][:2]
            st.caption("Alternatives: " + " · ".join(f"{f} ({res[f]['score']:.1f})" for f in alts))

    tabs = st.tabs([":material/person_pin: Player-role fit", ":material/shield: Opponent tendencies",
                    ":material/history: Observed usage", ":material/grid_on: Structure"])
    with tabs[0]:
        with ui.panel(f"Player-role fit in {pick}", "Fit combines experience in a related StatsBomb position with "
                      "how well the player's season profile matches the role.", key="fm_fit"):
            xi = pd.DataFrame(r["xi"])[["slot", "role", "player", "fit", "experience_fit", "profile_fit",
                                        "natural_position", "minutes_in_position"]]
            st.dataframe(xi.rename(columns={"slot": "Slot", "role": "Role", "player": "Player", "fit": "Fit",
                                            "experience_fit": "Experience fit", "profile_fit": "Profile fit",
                                            "natural_position": "Closest StatsBomb position",
                                            "minutes_in_position": "Minutes there"}),
                         hide_index=True, column_config={
                             "Fit": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                             "Experience fit": st.column_config.NumberColumn(format="%.2f"),
                             "Profile fit": st.column_config.NumberColumn(format="%.2f"),
                             "Minutes there": st.column_config.NumberColumn(format="%.0f")})
    with tabs[1]:
        if tend is None:
            st.info("No opponent selected — opponent component neutral (0.5).")
        else:
            with ui.panel(f"{ui.esc(opponent)}: {len(rules)} opponent rule{'s' if len(rules) != 1 else ''} triggered",
                          f"Percentiles among the other {len(da.teams()) - 1} teams ({tend['_n_matches']} matches for "
                          f"{ui.esc(opponent)} in this dataset). A rule fires when an indicator is outside the "
                          "35–65 % band.", key="fm_opp"):
                st.dataframe(pd.DataFrame([{"Indicator": TEND_LABEL.get(k, k), "Value": v["value"],
                                            "Percentile": v["percentile"]}
                                           for k, v in tend.items() if not k.startswith("_")]), hide_index=True,
                             column_config={"Value": st.column_config.NumberColumn(format="%.2f"),
                                            "Percentile": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                          format="%.2f")})
                if rules:
                    ui.evidence([f"Rule triggered: {desc}" for desc, _ in rules])
    with tabs[2]:
        used = {f: u for f, u in usage.items() if u["minutes"] > 0}
        top = max(used, key=lambda f: used[f]["minutes"]) if used else None
        with ui.panel(f"{ui.esc(team)} spent most time in {top} ({used[top]['minutes']:.0f} min)" if top
                      else f"No observed minutes in a candidate family for {ui.esc(team)}",
                      "StatsBomb formation codes mapped to the closest candidate family (e.g. 3-4-2-1 → 3-4-3). "
                      "Descriptive only: minutes in a formation are confounded with opponent, score and game state.",
                      key="fm_usage"):
            st.dataframe(pd.DataFrame([{"Family": f, "Minutes": u["minutes"], "Matches": u["matches"],
                                        "xG for /90": u["xg_for_p90"], "xG against /90": u["xg_against_p90"]}
                                       for f, u in usage.items()]), hide_index=True,
                         column_config={"Minutes": st.column_config.NumberColumn(format="%.0f"),
                                        **{c: st.column_config.NumberColumn(format="%.2f")
                                           for c in ["xG for /90", "xG against /90"]}})
    with tabs[3]:
        with ui.panel("Structural properties derived from formation slots",
                      "0–1 indices computed from slot positions; the tactical objective weights these.", key="fm_props"):
            st.dataframe(fe.PROPS.round(2).reset_index().rename(columns={"index": "Formation"}), hide_index=True)
    ui.limitation("Rankings combine expert-defined rules with real squad data. They support discussion, they do not "
                  "predict match outcomes. Observed usage is itself an input, so a team's own formation ranking high "
                  "is partly circular." + ("" if da.is_full_season() else " Opponent profiles come from one or two "
                                           f"matches, all against {da.PRIMARY_TEAM}."))
