"""Expected threat (xT): where the ball is dangerous, which teams create and concede threat, and how far
the model can be trusted (four leagues, 2015/16)."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.data.multi_league import LEAGUE_NAMES
from src.viz.pitch import (AXIS, BLUE, DIVERGING, GRID, INK, INK2, ORANGE, SEQ, pitch_figure, rgba,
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


BIN = 3


def _goal_marks(fig, goals, home, y_top, y_bot, end):
    for _, g in goals.iterrows():
        up = g["team"] == home
        fig.add_vline(g["elapsed"], line=dict(color=rgba(INK2, 0.5), width=1, dash="dot"))
        nm = g.get("display_name") or g["player"]
        who = nm.split()[-1] if isinstance(nm, str) and nm else "?"
        tag = " (pen)" if g["kind"] == "penalty" else " (o.g.)" if g["kind"] == "own goal" else ""
        fig.add_annotation(x=g["elapsed"], y=y_top if up else y_bot, text=f"⚽ {ui.esc(who)}{tag} {g['clock']}",
                           showarrow=False, yanchor="bottom" if up else "top", font=dict(size=11, color=INK),
                           xanchor="right" if g["elapsed"] > 0.88 * end else "left" if g["elapsed"] < 0.06 * end
                           else "center",
                           bgcolor="rgba(14,17,23,0.75)")


def momentum_chart(th, goals, meta, home, away):
    end = float(meta["total"])
    bins = np.arange(0, end + BIN, BIN)
    fig = go.Figure()
    top = 0.0
    for team, col, sign in [(home, BLUE, 1), (away, ORANGE, -1)]:
        d = th[th["team"] == team]
        v, _ = np.histogram(d["minute"] + 0.5, bins=bins, weights=d["xt_pos"])
        top = max(top, float(v.max()) if len(v) else 0)
        fig.add_trace(go.Bar(x=bins[:-1] + BIN / 2, y=sign * v, name=team, marker_color=col, marker_line_width=0,
                             width=BIN * 0.82, customdata=np.stack([bins[:-1], bins[1:], v], axis=1),
                             hovertemplate=f"{ui.esc(team)}<br>minutes %{{customdata[0]:.0f}}–%{{customdata[1]:.0f}}"
                                           "<br>xT gained %{customdata[2]:.2f}<extra></extra>"))
    top = max(top, 0.05) * 1.35
    fig.add_vline(float(meta["half_time"]), line=dict(color=INK2, width=1))
    fig.add_annotation(x=float(meta["half_time"]), y=top, text="half-time", showarrow=False, yanchor="top",
                       xanchor="left", xshift=4, font=dict(size=10, color=INK2))
    _goal_marks(fig, goals, home, top * 0.72, -top * 0.72, end)
    fig.update_layout(barmode="relative", bargap=0, yaxis=dict(range=[-top, top], title="xT gained per 3 minutes",
                                                              zeroline=True, zerolinecolor=AXIS),
                      xaxis=dict(title="playing time, minutes (stoppage time included)", range=[0, end + 1]))
    return style_figure(fig, 360)


def xg_race(shots, goals, meta, home, away):
    end = float(meta["total"])
    fig = go.Figure()
    top = 0.0
    for team, col in [(home, BLUE), (away, ORANGE)]:
        d = shots[shots["team"] == team].sort_values("elapsed")
        x = np.concatenate([[0], d["elapsed"].to_numpy(), [end]])
        y = np.concatenate([[0], d["xg"].cumsum().to_numpy(), [d["xg"].sum()]])
        top = max(top, float(y[-1]))
        fig.add_trace(go.Scatter(x=x, y=y, mode="lines", line=dict(color=col, width=2.5, shape="hv"), name=team,
                                 hoverinfo="skip"))
        fig.add_trace(go.Scatter(
            x=d["elapsed"], y=d["xg"].cumsum(), mode="markers", showlegend=False,
            marker=dict(size=6 + 30 * d["xg"], color=[col if gl else "rgba(0,0,0,0)" for gl in d["goal"]],
                        line=dict(color=col, width=1.5), symbol=["star" if gl else "circle" for gl in d["goal"]]),
            customdata=np.stack([d.get("display_name", d["player"]), d["xg"],
                                 np.where(d["goal"] == 1, "goal", "no goal")], axis=1),
            hovertemplate="%{customdata[0]}<br>xG %{customdata[1]:.2f} · %{customdata[2]}<extra></extra>"))
    og = goals[goals["kind"] == "own goal"]
    for _, g in og.iterrows():
        fig.add_annotation(x=g["elapsed"], y=0, text=f"own goal → {ui.esc(g['team'])} {g['clock']}", showarrow=True,
                           arrowcolor=INK2, ay=-30, font=dict(size=10, color=INK2))
    fig.add_vline(float(meta["half_time"]), line=dict(color=INK2, width=1))
    fig.update_layout(yaxis=dict(title="cumulative xG", range=[0, max(top, 0.5) * 1.15]),
                      xaxis=dict(title="playing time, minutes (stoppage time included)", range=[0, end + 1]))
    return style_figure(fig, 340)


def match_story(team):
    meta, th, shots, goals = (cl.timeline(n) for n in ("meta", "threat", "shots", "goals"))
    mine = meta[(meta["home_team"] == team) | (meta["away_team"] == team)]
    if mine.empty:
        return
    xg_tot = shots.groupby("match_id")["xg"].sum()
    labels = {r.match_id: f"{r.match_date} · {r.home_team} {r.home_score}–{r.away_score} {r.away_team}"
              for r in mine.itertuples()}
    ids = list(labels)
    default = int(xg_tot.reindex(ids).fillna(0).idxmax())
    mid = st.selectbox("Match", ids, index=ids.index(default), format_func=labels.get, key=f"xt_match_{team}",
                       help="Defaults to this team's match with the most combined xG.")
    m = mine[mine["match_id"] == mid].iloc[0]
    home, away = m["home_team"], m["away_team"]
    t, s, g = th[th["match_id"] == mid], shots[shots["match_id"] == mid], goals[goals["match_id"] == mid]
    g = g.sort_values("elapsed")
    xt_h, xt_a = (float(t.loc[t["team"] == x, "xt_pos"].sum()) for x in (home, away))
    xg_h, xg_a = (float(s.loc[s["team"] == x, "xg"].sum()) for x in (home, away))
    lead = home if xt_h >= xt_a else away
    share = max(xt_h, xt_a) / max(xt_h + xt_a, 1e-9)
    hs, as_ = int(m["home_score"]), int(m["away_score"])
    xg_lead, xg_trail = (home, away) if xg_h >= xg_a else (away, home)
    won = (hs > as_ and xg_lead == home) or (as_ > hs and xg_lead == away)
    lg, tg = (hs, as_) if xg_lead == home else (as_, hs)
    result = f"and won {lg}–{tg}" if won else f"but drew {lg}–{tg}" if hs == as_ else f"but lost {lg}–{tg}"
    with ui.panel(f"{ui.esc(lead)} gained {share * 100:.0f} % of the match's threat",
                  f"Momentum: xT gained by completed open-play passes and carries, in 3-minute bins — "
                  f"{ui.esc(home)} up (blue), {ui.esc(away)} down (orange). Dotted lines = goals.", key="xt_mom"):
        st.plotly_chart(momentum_chart(t, g, m, home, away), key="xt_mom_fig")
    with ui.panel(f"{ui.esc(xg_lead)} out-chanced {ui.esc(xg_trail)} {max(xg_h, xg_a):.2f} to {min(xg_h, xg_a):.2f} xG "
                  f"{result}",
                  "Cumulative StatsBomb xG; each circle is a shot (size = xG), stars are goals. Penalties included.",
                  key="xt_race"):
        st.plotly_chart(xg_race(s, g, m, home, away), key="xt_race_fig")


N_NODES, N_EDGES = 12, 14


def threat_network(team, league_key):
    pt, sp = cl.pair_threat(), cl.player_spots()
    nodes = sp[(sp["team"] == team) & (sp["league_key"] == league_key)].nlargest(N_NODES, "minutes")
    ids = set(nodes["player_id"])
    pos = nodes.set_index("player_id")
    e = pt[(pt["team"] == team) & (pt["league_key"] == league_key) & pt["passer_id"].isin(ids)
           & pt["receiver_id"].isin(ids)].nlargest(N_EDGES, "xt")
    fig = pitch_figure(height=470)
    if e.empty:
        return fig, e, pos
    wmax = float(e["xt"].max())
    for r in e.itertuples():
        a, b = pos.loc[r.passer_id], pos.loc[r.receiver_id]
        dx, dy = b["x"] - a["x"], b["y"] - a["y"]
        n = max(np.hypot(dx, dy), 1e-6)
        ox, oy = -dy / n * 1.1, dx / n * 1.1          # offset so A->B and B->A do not overlap
        x0, y0, x1, y1 = a["x"] + ox, a["y"] + oy, b["x"] + ox - dx / n * 3.2, b["y"] + oy - dy / n * 3.2
        w = 1.5 + 7 * r.xt / wmax
        fig.add_trace(go.Scatter(x=[x0, x1], y=[y0, y1], mode="lines", line=dict(color=rgba(BLUE, 0.35 + 0.5 * r.xt / wmax),
                                 width=w), hoverinfo="skip", showlegend=False))
        ang = float(np.degrees(np.arctan2(dx, -dy)))
        fig.add_trace(go.Scatter(
            x=[x1], y=[y1], mode="markers", showlegend=False,
            marker=dict(symbol="arrow", angle=ang, size=7 + 6 * r.xt / wmax, color=rgba(BLUE, 0.9)),
            hovertemplate=f"{ui.esc(a['display_name'])} → {ui.esc(b['display_name'])}<br>{r.xt:.2f} xT from "
                          f"{r.passes} passes<extra></extra>"))
    smax = max(float(nodes["xt"].max()), 1e-6)
    fig.add_trace(go.Scatter(
        x=nodes["x"], y=nodes["y"], mode="markers", showlegend=False,
        marker=dict(size=14 + 22 * nodes["xt"].clip(lower=0) / smax, color=ORANGE,
                    line=dict(color="#0e1117", width=2)),
        customdata=np.stack([nodes["display_name"], nodes["xt"], nodes["minutes"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>xT added %{customdata[1]:.2f} (season)<br>%{customdata[2]:.0f} "
                      "min<extra></extra>"))
    # labels: try below, above, right, left of each dot; skip a label that would overlap one already placed
    placed = []
    for n in nodes.sort_values("xt", ascending=False).itertuples():
        for ox, oy, xa, ya in [(0, 4.6, "center", "top"), (0, -4.6, "center", "bottom"), (3.2, 0, "left", "middle"),
                               (-3.2, 0, "right", "middle")]:
            lx, ly = n.x + ox, n.y + oy
            cx = lx + (5.5 if xa == "left" else -5.5 if xa == "right" else 0)
            if all(abs(cx - px) > 10 or abs(ly - py) > 3.6 for px, py in placed):
                placed.append((cx, ly))
                fig.add_annotation(x=lx, y=ly, text=ui.esc(n.display_name.split()[-1]), showarrow=False, xanchor=xa,
                                   yanchor=ya, font=dict(color=INK, size=11))
                break
    return fig, e, pos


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
    ui.plain(ctx, "Some places on the pitch are more dangerous than others. Expected threat (xT) measures, for every "
                  "spot, how likely the team is to score soon if it has the ball there. A pass or a dribble that moves "
                  "the ball to a more dangerous spot earns the difference — that is how players and teams are rated here.")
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

    if cl.pair_threat() is not None:
        fig, e, pos = threat_network(team, me["league_key"])
        if len(e):
            top_e = e.iloc[0]
            p_a, p_b = pos.loc[top_e["passer_id"], "display_name"], pos.loc[top_e["receiver_id"], "display_name"]
            n1, n2 = st.columns([1.6, 1])
            with n1:
                with ui.panel(f"{ui.esc(team)}'s most dangerous connection: {ui.esc(p_a)} → {ui.esc(p_b)}",
                              f"Threat network: the {len(e)} passer → receiver pairs whose completed open-play passes "
                              f"added the most xT over the season, among the {N_NODES} players with the most minutes. "
                              "Dots at each player's average passing / receiving spot; size = his own xT added. "
                              "Attacking left → right.", key="xt_net"):
                    st.plotly_chart(fig, key="xt_net_fig")
            with n2:
                with ui.panel("Top connections", "Season totals: they grow with the minutes two players share.",
                              key="xt_net_tbl"):
                    tbl = e.assign(Passer=e["passer_id"].map(pos["display_name"]),
                                   Receiver=e["receiver_id"].map(pos["display_name"]),
                                   per=e["xt"] / e["passes"])[["Passer", "Receiver", "passes", "xt", "per"]]
                    st.dataframe(tbl.rename(columns={"passes": "Passes", "xt": "xT", "per": "xT / pass"}),
                                 hide_index=True, height=470, column_config={
                                     "xT": st.column_config.NumberColumn(format="%.2f"),
                                     "xT / pass": st.column_config.NumberColumn(format="%.3f")})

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
    if cl.timeline_ready():
        ui.section("Match story", f"Any {ui.esc(team)} match of 2015/16: who had the momentum, and who made the chances.")
        match_story(team)
    ui.limitation("xT values ball location only: it cannot see defenders, team-mates or off-ball runs (no tracking "
                  "data), and it gives failed passes zero rather than a penalty. Use it to compare how players and "
                  "teams move the ball, not as a match prediction.")
