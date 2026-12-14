"""Expected threat (xT): where the ball is dangerous, which teams create and concede threat, and how far
the model can be trusted (four leagues, 2015/16)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.data.multi_league import LEAGUE_NAMES
from src.viz.pitch import (BLUE, DIVERGING, GRID, INK, INK2, ORANGE, SEQ, pitch_figure, rgba,
                           style_figure)

NX, NY = 16, 12
XC = (np.arange(NX) + 0.5) * 120 / NX
YC = (np.arange(NY) + 0.5) * 80 / NY


def zone_name(x, y):
    """Plain-language zone for a team attacking left -> right (StatsBomb: low y = the team's left touchline)."""
    third = "defensive third" if x < 40 else "middle third" if x < 80 else "final third"
    lane = ("left wing" if y < 18 else "left half-space" if y < 30 else "centre" if y <= 50 else
            "right half-space" if y <= 62 else "right wing")
    return f"{lane}, {third}"


def pitch_heat(z, scale, zmid=None, title_val="xT", fmt=".3f", height=430, zmin=None, zmax=None):
    fig = pitch_figure(height=height)
    hm = go.Heatmap(x=XC, y=YC, z=np.asarray(z).reshape(NY, NX), colorscale=scale, zmid=zmid, zmin=zmin, zmax=zmax,
                    xgap=1, ygap=1, opacity=0.92,
                    colorbar=dict(thickness=10, len=0.8, outlinewidth=0, tickfont=dict(color=INK2, size=10)),
                    hovertemplate=f"x %{{x:.0f}}, y %{{y:.0f}}<br>{title_val} %{{z:{fmt}}}<extra></extra>")
    fig.add_trace(hm)
    fig.data = (fig.data[-1],) + fig.data[:-1]
    fig.update_shapes(layer="above")
    return fig


def teams_scatter(prof, team):
    fig = go.Figure()
    for lg in cl.LEAGUES:
        d = prof[prof["league"] == lg]
        fig.add_trace(go.Scatter(
            x=d["xt_created_pm"], y=d["xt_conceded_pm"], mode="markers", name=lg,
            marker=dict(size=10, color=rgba(cl.LEAGUE_COLOR[lg], 0.8), line=dict(color="#0e1117", width=0.8)),
            customdata=np.stack([d["team"], d["points_pm"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b><br>xT created %{x:.2f} / match<br>xT conceded %{y:.2f} / match"
                          "<br>%{customdata[1]:.2f} points per match<extra></extra>"))
    notable = pd.concat([prof.nlargest(3, "xt_created_pm"), prof.nsmallest(2, "xt_conceded_pm")])
    for _, r in notable.drop_duplicates("team").iterrows():
        if r["team"] != team:
            fig.add_annotation(x=r["xt_created_pm"], y=r["xt_conceded_pm"], text=ui.esc(r["team"]), showarrow=False,
                               yshift=-13, font=dict(size=11, color=INK2))
    me = prof[prof["team"] == team]
    if len(me):
        m = me.iloc[0]
        fig.add_trace(go.Scatter(x=[m["xt_created_pm"]], y=[m["xt_conceded_pm"]], mode="markers+text",
                                 text=[ui.esc(team)], textposition="top center", textfont=dict(color=INK, size=13),
                                 marker=dict(size=19, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                                 showlegend=False, hoverinfo="skip"))
    fig.add_vline(prof["xt_created_pm"].mean(), line=dict(color=GRID, dash="dot"))
    fig.add_hline(prof["xt_conceded_pm"].mean(), line=dict(color=GRID, dash="dot"))
    fig.update_layout(xaxis_title="xT created per match (open-play passes and carries)",
                      yaxis=dict(title="xT conceded per match (axis reversed: up = concedes less)", autorange="reversed"))
    return style_figure(fig, 470)


def lolo_chart(v):
    fig = go.Figure()
    leagues = list(v["leave_one_league_out"])
    names = [cl.LEAGUE_SHORT.get(LEAGUE_NAMES.get(k, k), k) for k in leagues]
    for key, lab, col, dy in [("xt_other_leagues", "xT fitted on the other three leagues", BLUE, -0.12),
                              ("distance_to_goal", "Distance to goal (baseline)", ORANGE, 0.12)]:
        auc = [v["leave_one_league_out"][k]["shot"][f"auc_{key}"] for k in leagues]
        ci = [v["leave_one_league_out"][k]["shot"][f"ci_{key}"] for k in leagues]
        fig.add_trace(go.Scatter(
            x=auc, y=np.arange(len(leagues)) + dy, mode="markers", name=lab,
            marker=dict(size=10, color=col),
            error_x=dict(type="data", symmetric=False, array=[c[1] - a for a, c in zip(auc, ci)],
                         arrayminus=[a - c[0] for a, c in zip(auc, ci)], color=col, thickness=1.5),
            hovertemplate="AUC %{x:.3f}<extra>" + lab + "</extra>"))
    fig.update_layout(yaxis=dict(tickvals=list(range(len(leagues))), ticktext=names, autorange="reversed"),
                      xaxis_title="AUC: does the possession produce a shot? (held-out league)")
    return style_figure(fig, 300)


def reliability_chart(v):
    m = v["split_half_reliability"]["metrics"]
    keys = sorted(m, key=lambda k: m[k]["spearman"])
    fig = go.Figure(go.Bar(
        x=[m[k]["spearman"] for k in keys], y=[m[k]["label"] for k in keys], orientation="h",
        marker_color=[BLUE if k.startswith("xt") else rgba(INK2, 0.55) for k in keys], marker_line_width=0, width=0.6,
        error_x=dict(type="data", symmetric=False, color=INK2, thickness=1.2,
                     array=[m[k]["ci95"][1] - m[k]["spearman"] for k in keys],
                     arrayminus=[m[k]["spearman"] - m[k]["ci95"][0] for k in keys]),
        hovertemplate="%{y}: ρ = %{x:.2f}<extra></extra>"))
    fig.update_layout(xaxis=dict(range=[0, 1], title="Spearman ρ, one half of matches vs the other"))
    return style_figure(fig, 300)


def render(ctx):
    title, q = "Expected threat (xT)", "Where is the ball dangerous — and who moves it there?"
    if not cl.ready():
        ui.page_header(title, q)
        cl.missing_note()
        return
    g, v, prof = cl.grids(), cl.validation(), cl.team_profiles()
    prof = prof.merge(cl.team_style()[["league_key", "team", "points_pm"]], on=["league_key", "team"], how="left")
    ui.page_header(title, q, context=[cl.CONTEXT, f"<b>{v['n_valued_moves']:,}</b> completed open-play moves valued"],
                   tag_keys=("sb", "stat"))
    teams = prof.sort_values("xt_created_pm", ascending=False)["team"].tolist()
    default = ctx.get("team") if ctx.get("team") in teams else teams[0]
    with ui.toolbar("threat"):
        c1, c2 = st.columns([1.6, 1.4])
        source = c1.segmented_control("Grid fitted on", ["All four"] + cl.LEAGUES, default="All four", key="xt_src")
        team = c2.selectbox("Team", teams, index=teams.index(default), key="xt_team",
                            format_func=lambda t: f"{t} ({cl.LEAGUE_SHORT[prof.set_index('team').loc[t, 'league']]})")
    source = source or "All four"
    key_of = {cl.LEAGUES[i]: k for i, k in enumerate(["epl_2015_16", "laliga_2015_16", "seriea_2015_16",
                                                      "ligue1_2015_16"])}
    grid = np.array(g["pooled"]["xt"] if source == "All four" else g["leagues"][key_of[source]]["xt"])
    pooled = np.array(g["pooled"]["xt"])
    best_cell = int(np.argmax(grid))
    lolo = v["leave_one_league_out"]
    diffs = [lolo[k]["shot"]["diff_xt_other_vs_distance_ci95"] for k in lolo]
    worse = sum(d[1] < 0 for d in diffs)
    rel = v["split_half_reliability"]["metrics"]
    me = prof[prof["team"] == team].iloc[0]
    corr = min(v["grid_correlation_between_leagues"].values())
    ui.takeaways([
        ("Most dangerous zone", f"{grid[best_cell]:.2f} goals",
         "expected value of having the ball in the central six-yard area: shots now or later in the possession"),
        ("Top threat creator", f"{ui.esc(teams[0])}",
         f"{prof['xt_created_pm'].max():.2f} xT per match from open-play passes and carries"),
        (f"{team}", f"{me['xt_created_pm']:.2f} created · {me['xt_conceded_pm']:.2f} conceded",
         f"per match; {int((prof['xt_created_pm'] > me['xt_created_pm']).sum()) + 1} of {len(prof)} teams on creation"),
        ("Same grid in every league", f"r ≥ {corr:.3f}",
         "the four leagues produce near-identical threat surfaces, so one pooled grid is used"),
        ("Honest check", "xT ≈ distance to goal",
         f"as a location score it does not beat distance to goal in any held-out league "
         f"({worse} of 4 slightly worse); its use is valuing moves, not ranking spots"),
    ])

    left, right = st.columns(2)
    with left:
        with ui.panel(f"Danger rises steeply only in the last 20 metres ({source.lower() if source == 'All four' else source})",
                      "xT of each zone: the chance that a possession with the ball here ends in a goal (via xG), "
                      "from open play. Attacking left → right.", key="xt_grid"):
            st.plotly_chart(pitch_heat(grid, SEQ, title_val="xT"), key="xt_grid_fig")
    with right:
        if source == "All four":
            z = cl.team_zones()
            t = z[z["team"] == team].set_index("zone")["xt_pm"].reindex(range(NX * NY), fill_value=0)
            lg_avg = (z[z["league_key"] == me["league_key"]].pivot_table(index="zone", columns="team", values="xt_pm",
                                                                           fill_value=0).mean(axis=1)
                      .reindex(range(NX * NY), fill_value=0))
            d = (t - lg_avg).to_numpy()
            lim = float(np.abs(d).max()) or 1.0
            hot = int(np.argmax(d))
            with ui.panel(f"{ui.esc(team)} create the most extra threat from the {zone_name(XC[hot % NX], YC[hot // NX])}",
                          f"xT added per match by where the move started, minus the {me['league']} average team. "
                          "Blue = more than average, red = less.", key="xt_team"):
                st.plotly_chart(pitch_heat(d, DIVERGING, zmid=0, zmin=-lim, zmax=lim, title_val="vs league avg"),
                                key="xt_team_fig")
        else:
            d = grid - pooled
            lim = float(np.abs(d).max()) or 1.0
            with ui.panel(f"{source} vs the pooled grid: differences are tiny (max {lim:.3f})",
                          "xT of this league minus xT of all four. Blue = more dangerous here than average.",
                          key="xt_diff"):
                st.plotly_chart(pitch_heat(d, DIVERGING, zmid=0, zmin=-lim, zmax=lim, title_val="difference"),
                                key="xt_diff_fig")

    top = prof.loc[prof["xt_created_pm"].idxmax()]
    tight = prof.loc[prof["xt_conceded_pm"].idxmin()]
    with ui.panel(f"{ui.esc(top['team'])} create the most threat; {ui.esc(tight['team'])} concede the least",
                  "All 80 teams. Right = create more threat per match, up = concede less. Dotted lines = averages.",
                  key="xt_teams"):
        st.plotly_chart(teams_scatter(prof, team), key="xt_teams_fig")

    a, b = st.columns(2)
    with a:
        with ui.panel("As a location score, xT ties with distance to goal",
                      "Leave-one-league-out: xT fitted on three leagues scores one random action per possession of the "
                      "fourth. 95 % CIs from a bootstrap over matches.", key="xt_lolo"):
            st.plotly_chart(lolo_chart(v), key="xt_lolo_fig")
    with b:
        xr = rel["xt"]
        with ui.panel(f"Player xT per 90 is a stable trait (split-half ρ = {xr['spearman']:.2f})",
                      f"{v['split_half_reliability']['n_players']:,} players with ≥ "
                      f"{v['split_half_reliability']['min_minutes_each_half']} minutes in each half of their matches; "
                      "blue = xT measures, grey = simpler per-90 volumes.", key="xt_rel"):
            st.plotly_chart(reliability_chart(v), key="xt_rel_fig")
    ui.limitation("xT values ball location only: it cannot see defenders, team-mates or off-ball runs (no tracking "
                  "data), and it gives failed passes zero rather than a penalty. Use it to compare how players and "
                  "teams move the ball, not as a match prediction.")
