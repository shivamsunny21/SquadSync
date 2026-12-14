"""League DNA: the style of 80 teams and four leagues on one map (2015/16), and teams that play alike."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import GRID, INK, INK2, rgba, style_figure

DOT_FEATURES = ["pass_share", "pass_accuracy", "long_pass_share", "crosses", "through_balls", "high_press_share",
                "defensive_line_height", "ppda", "counter_shots", "set_piece_xg", "xt_created_pm", "shots"]


def lc(label):
    """Lower-case the first letter unless the word is an acronym or a symbol like xT / xG / PPDA."""
    return label if label[1:2].isupper() else label[:1].lower() + label[1:]


def axis_name(load, pc, labels):
    s = pd.Series(load[pc])
    pos = [labels[k] for k in s.sort_values(ascending=False).index[:2]]
    neg = [labels[k] for k in s.sort_values().index[:2]]
    side = lambda k: "less pressing (higher PPDA)" if k == "ppda" else f"more {lc(labels[k])}"  # noqa: E731
    return (f"← {side(s.sort_values().index[0])}   ·   {side(s.sort_values(ascending=False).index[0])} →",
            pos, neg)


def style_map(ts, team, xlab, ylab):
    fig = go.Figure()
    for lg in cl.LEAGUES:
        d = ts[ts["league"] == lg]
        fig.add_trace(go.Scatter(
            x=d["pc1"], y=d["pc2"], mode="markers", name=lg,
            marker=dict(size=11, color=rgba(cl.LEAGUE_COLOR[lg], 0.82), line=dict(color="#0e1117", width=0.8)),
            customdata=np.stack([d["team"], d["points_pm"], d["nearest"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]:.2f} pts/match<br>plays like: %{customdata[2]}"
                          "<extra></extra>"))
    ext = pd.concat([ts.nlargest(2, "pc1"), ts.nsmallest(2, "pc1"), ts.nlargest(2, "pc2"), ts.nsmallest(2, "pc2")])
    for _, r in ext.drop_duplicates("team").iterrows():
        if r["team"] != team:
            fig.add_annotation(x=r["pc1"], y=r["pc2"], text=ui.esc(r["team"]), showarrow=False, yshift=-13,
                               font=dict(size=11, color=INK2))
    m = ts[ts["team"] == team].iloc[0]
    fig.add_trace(go.Scatter(x=[m["pc1"]], y=[m["pc2"]], mode="markers+text", text=[ui.esc(team)],
                             textposition="top center", textfont=dict(color=INK, size=13), showlegend=False,
                             marker=dict(size=20, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                             hoverinfo="skip"))
    fig.add_vline(0, line=dict(color=GRID, dash="dot"))
    fig.add_hline(0, line=dict(color=GRID, dash="dot"))
    fig.update_layout(xaxis=dict(title=xlab, zeroline=False), yaxis=dict(title=ylab, zeroline=False))
    return style_figure(fig, 520)


def league_dots(ts, labels):
    z = ts.copy()
    for f in DOT_FEATURES:
        z[f] = (z[f] - z[f].mean()) / z[f].std()
    means = z.groupby("league")[DOT_FEATURES].mean()
    order = means.std().sort_values(ascending=False).index.tolist()
    fig = go.Figure()
    for f in order:
        fig.add_shape(type="line", x0=means[f].min(), x1=means[f].max(), y0=labels[f], y1=labels[f],
                      line=dict(color=GRID, width=3), layer="below")
    for lg in cl.LEAGUES:
        if lg in means.index:
            fig.add_trace(go.Scatter(
                x=[means.loc[lg, f] for f in order], y=[labels[f] for f in order], mode="markers", name=lg,
                marker=dict(size=12, color=cl.LEAGUE_COLOR[lg], line=dict(color="#0e1117", width=1)),
                hovertemplate="%{y}: %{x:+.2f} SD<extra>" + lg + "</extra>"))
    fig.add_vline(0, line=dict(color=INK2, width=1))
    fig.update_layout(xaxis_title="league mean in SD units (0 = average team)",
                      yaxis=dict(autorange="reversed"))
    return style_figure(fig, 470), means, order


def points_chart(ts, team):
    d = ts.assign(xt_diff=ts["xt_created_pm"] - ts["xt_conceded_pm"])
    r = float(np.corrcoef(d["xt_diff"], d["points_pm"])[0, 1])
    fig = go.Figure()
    for lg in cl.LEAGUES:
        s = d[d["league"] == lg]
        fig.add_trace(go.Scatter(
            x=s["xt_diff"], y=s["points_pm"], mode="markers", name=lg,
            marker=dict(size=9, color=rgba(cl.LEAGUE_COLOR[lg], 0.8), line=dict(color="#0e1117", width=0.6)),
            customdata=s["team"], hovertemplate="<b>%{customdata}</b><br>xT difference %{x:+.2f}<br>"
                                                "%{y:.2f} points per match<extra></extra>"))
    k, b = np.polyfit(d["xt_diff"], d["points_pm"], 1)
    xs = np.linspace(d["xt_diff"].min(), d["xt_diff"].max(), 20)
    fig.add_trace(go.Scatter(x=xs, y=k * xs + b, mode="lines", line=dict(color=INK2, dash="dash", width=1.5),
                             name="least-squares line", hoverinfo="skip"))
    m = d[d["team"] == team].iloc[0]
    fig.add_trace(go.Scatter(x=[m["xt_diff"]], y=[m["points_pm"]], mode="markers", showlegend=False,
                             marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                             hoverinfo="skip"))
    fig.update_layout(xaxis_title="xT created − xT conceded, per match", yaxis_title="points per match")
    return style_figure(fig, 420), r


def render(ctx):
    title, q = "League DNA", "How do the four leagues and their 80 teams differ in style — and who plays alike?"
    if not cl.ready():
        ui.page_header(title, q)
        cl.missing_note()
        return
    ts, pca = cl.team_style(), cl.team_pca()
    labels = pca["labels"]
    ui.page_header(title, q, context=[cl.CONTEXT, "<b>80</b> teams · team-match averages"], tag_keys=("sb", "desc"))
    ui.plain(ctx, "Each dot is a team. Teams close together play a similar style — how much they keep the ball, how "
                  "high they press, how often they cross. The map squeezes 17 style measures into two directions so "
                  "they can be drawn.")
    teams = sorted(ts["team"])
    default = ctx.get("team") if ctx.get("team") in teams else "Barcelona"
    with ui.toolbar("dna"):
        c1, _ = st.columns([1.4, 2])
        team = c1.selectbox("Highlight team", teams, index=teams.index(default) if default in teams else 0,
                            key="dna_team", format_func=lambda t: f"{t} ({cl.LEAGUE_SHORT[ts.set_index('team').loc[t, 'league']]})")
    ev = pca["explained_variance_ratio"]
    xlab, pos1, neg1 = axis_name(pca["loadings"], "pc1", labels)
    ylab, pos2, neg2 = axis_name(pca["loadings"], "pc2", labels)
    fig_dots, means, order = league_dots(ts, labels)
    lead = order[0]
    hi, lo = means[lead].idxmax(), means[lead].idxmin()
    fig_pts, r = points_chart(ts, team)
    me = ts[ts["team"] == team].iloc[0]
    other = [s.split(" (")[0] for s in me["nearest"].split(" · ")]
    ui.takeaways([
        ("Main style axis", f"{ev[0] * 100:.0f} % of differences",
         f"{ui.esc(pos1[0])} and {ui.esc(lc(pos1[1]))} vs {ui.esc(lc(neg1[0]))}"),
        ("Second axis", f"{ev[1] * 100:.0f} %", f"{ui.esc(pos2[0])} vs {ui.esc(lc(neg2[0]))}"),
        ("Biggest league difference", ui.esc(labels[lead]),
         f"highest in {ui.esc(hi)}, lowest in {ui.esc(lo)} ({means.loc[hi, lead] - means.loc[lo, lead]:.1f} SD apart)"),
        (f"Plays most like {team}", ui.esc(other[0]), f"then {ui.esc(other[1])} and {ui.esc(other[2])}"),
        ("Does threat buy points?", f"r = {r:.2f}", "between xT difference per match and points per match, 80 teams"),
    ])
    with ui.panel(f"One map of 80 teams: {ui.esc(team)} highlighted",
                  f"Principal components of {len(labels)} standardised team-match averages (explaining "
                  f"{(ev[0] + ev[1]) * 100:.0f} % of the variation). Close = similar style. Hover for the three "
                  "nearest teams in any league.", key="dna_map"):
        st.plotly_chart(style_map(ts, team, xlab, ylab), key="dna_map_fig")
    a, b = st.columns(2)
    with a:
        with ui.panel(f"Leagues differ most on {ui.esc(lc(labels[lead]))}",
                      "League averages of 12 style measures, in standard deviations of the 80 teams (0 = average "
                      "team). Grey bar = spread between leagues; sorted by that spread.", key="dna_dots"):
            st.plotly_chart(fig_dots, key="dna_dots_fig")
    with b:
        with ui.panel(f"Out-threatening opponents goes with points (r = {r:.2f})",
                      "Each dot is a team-season: open-play xT created minus conceded per match vs points per match. "
                      "Correlation, not cause: good teams also have better players.", key="dna_pts"):
            st.plotly_chart(fig_pts, key="dna_pts_fig")
    with ui.details("Team style table (80 teams)"):
        cols = ["team", "league", "points_pm"] + DOT_FEATURES + ["nearest"]
        st.dataframe(ts[cols].rename(columns={**labels, "team": "Team", "league": "League", "points_pm": "Pts/match",
                                              "nearest": "Plays like"}).round(3), hide_index=True)
    ui.limitation("Team style here is the season average of event-derived measures (PPDA is a proxy, not the "
                  "official metric). It describes 2015/16; squads and coaches have changed since.")
