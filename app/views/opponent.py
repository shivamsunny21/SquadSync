"""Opposition report: everything SquadSync can say about one of the 80 teams of 2015/16, on one page
(season story, shots for and against, how chances start, behaviour by score, threat network, key players)."""

import html

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import (AQUA, BLUE, DIVERGING, GRID, INK, INK2, MUTED, ORANGE, PITCH_BG, YELLOW, pitch_figure,
                           rgba, style_figure, vertical_half_pitch)

ORIGINS = ["Open play", "Corner / free kick", "Counter-attack", "Penalty"]
ORIGIN_COLOR = dict(zip(ORIGINS, [BLUE, ORANGE, AQUA, YELLOW]))
ORIGIN_HELP = ("How the possession that led to the shot began (StatsBomb play pattern): from a corner or free kick, "
               "a counter-attack, a penalty, or anything else (open play, including throw-ins and goal kicks). "
               "A possession that starts at a corner can still contain many passes.")
STATES = ["trailing", "level", "leading"]
MIN_STATE = 90


def origin(s):
    pp = s["play_pattern"].astype(str)
    return np.select([s["penalty"].astype(bool), pp.isin(["From Corner", "From Free Kick"]) | s["set_piece"].astype(bool),
                      pp.eq("From Counter")], ["Penalty", "Corner / free kick", "Counter-attack"], "Open play")


def league_table(meta, league_key):
    m = meta[meta["league_key"] == league_key]
    rows = []
    for r in m.itertuples():
        for t, gf, ga in ((r.home_team, r.home_score, r.away_score), (r.away_team, r.away_score, r.home_score)):
            rows.append((t, int(gf), int(ga), 3 if gf > ga else 1 if gf == ga else 0, gf > ga, gf == ga, gf < ga))
    df = pd.DataFrame(rows, columns=["team", "gf", "ga", "pts", "w", "d", "l"]).groupby("team").agg(
        played=("pts", "size"), w=("w", "sum"), d=("d", "sum"), l=("l", "sum"), gf=("gf", "sum"), ga=("ga", "sum"),
        pts=("pts", "sum"))
    df["gd"] = df["gf"] - df["ga"]
    df = df.sort_values(["pts", "gd", "gf"], ascending=False)
    df["pos"] = np.arange(1, len(df) + 1)
    return df


def team_matches(meta, shots, team):
    m = meta[(meta["home_team"] == team) | (meta["away_team"] == team)].copy()
    home = m["home_team"] == team
    m["opp"] = np.where(home, m["away_team"], m["home_team"])
    m["venue"] = np.where(home, "home", "away")
    m["gf"] = np.where(home, m["home_score"], m["away_score"]).astype(int)
    m["ga"] = np.where(home, m["away_score"], m["home_score"]).astype(int)
    m["result"] = np.select([m["gf"] > m["ga"], m["gf"] == m["ga"]], ["W", "D"], "L")
    s = shots[shots["match_id"].isin(m["match_id"])]
    xf = s[s["team"] == team].groupby("match_id")["xg"].sum()
    xa = s[s["team"] != team].groupby("match_id")["xg"].sum()
    m["xg_for"] = m["match_id"].map(xf).fillna(0.0)
    m["xg_against"] = m["match_id"].map(xa).fillna(0.0)
    m = m.sort_values("match_date").reset_index(drop=True)
    m["n"] = np.arange(1, len(m) + 1)
    return m


def season_chart(m):
    fig = go.Figure()
    cd = np.stack([m["match_date"], m["venue"], m["opp"], m["gf"], m["ga"], m["xg_for"], m["xg_against"]], axis=1)
    hover = ("<b>%{customdata[0]}</b> · %{customdata[1]} vs %{customdata[2]}<br>score %{customdata[3]}–"
             "%{customdata[4]}<br>xG %{customdata[5]:.2f} – %{customdata[6]:.2f}<extra></extra>")
    fig.add_trace(go.Bar(x=m["n"], y=m["xg_for"], name="xG for", marker_color=BLUE, marker_line_width=0,
                         customdata=cd, hovertemplate=hover))
    fig.add_trace(go.Bar(x=m["n"], y=-m["xg_against"], name="xG against (below zero)", marker_color=rgba(INK2, 0.55),
                         marker_line_width=0, customdata=cd, hovertemplate=hover))
    roll = (m["xg_for"] - m["xg_against"]).rolling(5, min_periods=3).mean()
    fig.add_trace(go.Scatter(x=m["n"], y=roll, mode="lines", name="xG difference, 5-match average",
                             line=dict(color=INK, width=2), hovertemplate="match %{x}: %{y:+.2f}<extra></extra>"))
    top = float(m["xg_for"].max()) + 0.45
    fig.add_trace(go.Scatter(x=m["n"], y=[top] * len(m), mode="text", showlegend=False, hoverinfo="skip",
                             text=[f"<b>{r}</b>" if r == "W" else r for r in m["result"]],
                             textfont=dict(size=10, color=[INK if r == "W" else INK2 for r in m["result"]])))
    fig.add_hline(0, line=dict(color=GRID))
    fig.update_layout(barmode="relative", bargap=0.22,
                      xaxis=dict(title="match, in date order (letters: result W / D / L)", dtick=5),
                      yaxis=dict(title="xG", range=[-float(m["xg_against"].max()) - 0.3, top + 0.35]))
    return style_figure(fig, 380)


def shot_map(s, show_legend=True):
    fig = vertical_half_pitch(height=470)
    for goal in (False, True):            # goals drawn last, on top
        for o in ORIGINS:
            g = s[(s["origin"] == o) & (s["goal"].astype(bool) == goal)]
            if g.empty:
                continue
            fig.add_trace(go.Scatter(
                x=g["y"], y=g["x"], mode="markers", name=o, legendgroup=o, showlegend=show_legend and not goal,
                marker=dict(size=(8 if goal else 4) + 22 * np.sqrt(g["xg"].clip(0, 1)),
                            symbol="star" if goal else "circle",
                            color=ORIGIN_COLOR[o] if goal else rgba(ORIGIN_COLOR[o], 0.4),
                            line=dict(color=INK if goal else PITCH_BG, width=1.2 if goal else 0.8)),
                customdata=np.stack([g["display_name"], g["match_date"], g["opp"], g["xg"]], axis=1),
                hovertemplate="<b>%{customdata[0]}</b><br>%{customdata[1]} vs %{customdata[2]}<br>xG "
                              f"%{{customdata[3]:.2f}} · {o}{' · GOAL' if goal else ''}<extra></extra>"))
    fig.update_layout(showlegend=show_legend)
    return fig


def origin_chart(t_for, t_against, lg_for):
    fig = go.Figure()
    y = ORIGINS[::-1]
    for name, vals, dy in (("created", t_for, 0.2), ("conceded", t_against, -0.2)):
        fig.add_trace(go.Bar(
            y=[i + dy for i in range(len(y))], x=[vals.get(o, 0) for o in y], orientation="h", width=0.36,
            name=f"xG {name} per match", marker_line_width=0, showlegend=False,
            marker_color=[ORIGIN_COLOR[o] if name == "created" else rgba(ORIGIN_COLOR[o], 0.4) for o in y],
            text=[f"{name} {vals.get(o, 0):.2f}" for o in y], textposition="outside",
            textfont=dict(color=INK2, size=11), cliponaxis=False,
            hovertemplate="%{text}<extra></extra>"))
    fig.add_trace(go.Scatter(y=[i + 0.2 for i in range(len(y))], x=[lg_for.get(o, 0) for o in y], mode="markers",
                             name="league average (created)", marker=dict(symbol="line-ns", size=16,
                                                                          line=dict(color=INK, width=2.5)),
                             hovertemplate="league average %{x:.2f}<extra></extra>"))
    fig.update_layout(yaxis=dict(tickvals=list(range(len(y))), ticktext=y),
                      xaxis=dict(title="xG per match (solid = created, faded = conceded)"), bargap=0.1)
    fig.update_xaxes(range=[0, max(max(t_for.values(), default=0), max(t_against.values(), default=0),
                                   max(lg_for.values(), default=0)) * 1.35 + 0.05])
    return style_figure(fig, 330)


def state_chart(prof, lg):
    fig = go.Figure()
    share = [prof.get(s, {}).get("share", np.nan) * 100 for s in STATES]
    mins = [prof.get(s, {}).get("minutes", 0) for s in STATES]
    colors = [BLUE if m >= MIN_STATE else rgba(MUTED, 0.6) for m in mins]
    fig.add_trace(go.Bar(x=STATES, y=share, marker_color=colors, marker_line_width=0, width=0.5, name="this team",
                         text=[f"{v:.0f}%<br><span style='font-size:10px'>{m:,} min</span>" if not np.isnan(v) else "—"
                               for v, m in zip(share, mins)], textposition="outside", cliponaxis=False,
                         textfont=dict(color=INK2, size=11), hovertemplate="%{x}: %{y:.1f} % of the threat<extra></extra>"))
    fig.add_trace(go.Scatter(x=STATES, y=[lg[s] * 100 for s in STATES], mode="markers", name="league, all teams",
                             marker=dict(symbol="line-ew", size=40, line=dict(color=INK, width=2.5)),
                             hovertemplate="league: %{y:.1f} %<extra></extra>"))
    fig.add_hline(50, line=dict(color=GRID, dash="dot"))
    fig.update_layout(yaxis=dict(title="share of the match's threat (xT), %", range=[0, 100]),
                      xaxis=dict(title="score state at the time"))
    return style_figure(fig, 330)


def state_profile(gst, league_key, team):
    t = gst[(gst["league_key"] == league_key) & (gst["team"] == team)].groupby("state")[
        ["minutes", "xt_for", "xt_against", "xg_for", "xg_against"]].sum()
    out = {}
    for s, r in t.iterrows():
        tot = r["xt_for"] + r["xt_against"]
        out[s] = {"minutes": int(r["minutes"]), "share": float(r["xt_for"] / tot) if tot > 0 else np.nan,
                  "xg_for_p90": float(r["xg_for"] / max(r["minutes"], 1) * 90),
                  "xg_against_p90": float(r["xg_against"] / max(r["minutes"], 1) * 90)}
    lg = gst[gst["league_key"] == league_key].groupby("state")[["xt_for", "xt_against"]].sum()
    lg_share = {s: float(lg.loc[s, "xt_for"] / (lg.loc[s, "xt_for"] + lg.loc[s, "xt_against"])) for s in STATES}
    return out, lg_share


def report_md(team, league, tab, m, take, origin_for, gs, keyp, league_key=None):
    r = tab.loc[team]
    lines = [f"# Opposition report: {team} ({league} 2015/16)", "",
             "Source: StatsBomb Open Data (events), SquadSync. Event data only: no off-ball tracking.", "",
             f"* Record: {int(r['w'])}-{int(r['d'])}-{int(r['l'])}, goals {int(r['gf'])}-{int(r['ga'])}, "
             f"{int(r['pts'])} points, position {int(r['pos'])} by points and goal difference.",
             f"* xG per match: {m['xg_for'].mean():.2f} for, {m['xg_against'].mean():.2f} against (StatsBomb xG).",
             "* xG created by how the possession began: " +
             ", ".join(f"{o} {origin_for.get(o, 0):.2f}" for o in ORIGINS) + " per match."]
    if gs:
        lines.append("* Share of the threat by score state: " + ", ".join(
            f"{s} {gs[s]['share'] * 100:.0f} % ({gs[s]['minutes']} min)" for s in STATES if s in gs) +
            ". Observational, not causal.")
    _, rt, _ = cl.regains()
    if rt is not None:
        me = rt[(rt["team"] == team) & (rt["league_key"] == league_key)]
        if len(me):
            me = me.iloc[0]
            lines.append(f"* Ball regains (proxy: first action of each open-play possession): on average "
                         f"{me['mean_x'] / 1.2:.0f} % of the way up the pitch, {me['high_share'] * 100:.0f} % in the "
                         f"attacking third.")
            lines.append(f"* Set pieces: {me['corners_pm']:.1f} corners per match at {me['corner_xg_per']:.3f} xG each; "
                         f"they concede {me['corner_xg_per_against']:.3f} xG per corner faced and "
                         f"{me['free_kick_xg_per_against']:.3f} per free kick faced.")
    lines += [f"* {lab}: {txt}" for lab, txt in take]
    lines += ["", "## Key players (>= 900 minutes)", "", "| Player | Pos | Min | xT/90 | npxG+xA/90 |", "|---|---|---|---|---|"]
    lines += [f"| {p.display_name} | {p.position} | {p.minutes:.0f} | {p.xt_p90:.3f} | {p.end_product_p90:.2f} |"
              for p in keyp.itertuples()]
    lines += ["", "## Matches", "", "| Date | Venue | Opponent | Score | xG |", "|---|---|---|---|---|"]
    lines += [f"| {x.match_date} | {x.venue} | {x.opp} | {x.gf}–{x.ga} | {x.xg_for:.2f}–{x.xg_against:.2f} |"
              for x in m.itertuples()]
    return "\n".join(lines) + "\n"


def matchup_chart(rows):
    fig = go.Figure()
    y = rows["origin"].tolist()[::-1]
    r = rows.set_index("origin").loc[y]
    for col, name, color, dy in (("attack", "your attack: xG created", BLUE, 0.18),
                                 ("defence", "their defence: xG conceded", rgba(INK2, 0.6), -0.18)):
        fig.add_trace(go.Bar(
            y=[i + dy for i in range(len(y))], x=r[col], orientation="h", width=0.34, name=name, marker_color=color,
            marker_line_width=0, text=[f"{v:.0f}" for v in r[col]], textposition="outside", cliponaxis=False,
            textfont=dict(color=INK2, size=11), hovertemplate="%{x:.0f} (100 = average of 80 teams)<extra></extra>"))
    fig.add_vline(100, line=dict(color=INK, width=1.5, dash="dot"))
    fig.update_layout(yaxis=dict(tickvals=list(range(len(y))), ticktext=y),
                      xaxis=dict(title="index, 100 = average team (per match)",
                                 range=[0, max(220, float(r[["attack", "defence"]].max().max()) * 1.18)]), bargap=0.1)
    return style_figure(fig, 300)


def matchup_section(team, league_key, ctx, ts):
    prof = cl.origin_profile()
    others = sorted(t for t in ts["team"] if t != team)
    lg_of = ts.set_index("team")["league"]
    focus = ctx.get("team")
    default = focus if focus in others else next((t for t in others if lg_of[t] == lg_of[team]), others[0])
    with ui.panel("Matchup: where your attack meets their defence",
                  "Your team's xG created per match by how the possession began, and this opponent's xG conceded the "
                  "same way, both as an index (100 = average of all 80 teams). A route where both bars are high is "
                  "where your strength meets their weakness. Season averages, not a match forecast.", key="op_match"):
        mine = st.selectbox("Your team", others, index=others.index(default), key=f"op_mine_{team}",
                            format_func=lambda t: f"{t} ({cl.LEAGUE_SHORT[lg_of[t]]})")
        my_key = ts.set_index("team").loc[mine, "league_key"]
        avg = prof.groupby("origin")[["xg_for_pm", "xg_against_pm"]].mean()
        a = prof[(prof["team"] == mine) & (prof["league_key"] == my_key)].set_index("origin")
        d = prof[(prof["team"] == team) & (prof["league_key"] == league_key)].set_index("origin")
        rows = pd.DataFrame({"origin": ORIGINS,
                             "attack": [a.loc[o, "xg_for_pm"] / avg.loc[o, "xg_for_pm"] * 100 for o in ORIGINS],
                             "defence": [d.loc[o, "xg_against_pm"] / avg.loc[o, "xg_against_pm"] * 100
                                         for o in ORIGINS]})
        rows["edge"] = rows["attack"] * rows["defence"] / 100
        best = rows.loc[rows["edge"].idxmax()]
        st.markdown(f'<div class="ss-note">Best route for <b>{ui.esc(mine)}</b>: <b>{best["origin"].lower()}</b> — '
                    f"you create {best['attack']:.0f} and they concede {best['defence']:.0f} (100 = average).</div>",
                    unsafe_allow_html=True)
        st.plotly_chart(matchup_chart(rows), key="op_match_fig")
        meta, ep = cl.timeline("meta"), cl.expected_points_table()
        h2h = meta[((meta["home_team"] == mine) & (meta["away_team"] == team))
                   | ((meta["home_team"] == team) & (meta["away_team"] == mine))]
        if len(h2h):
            lines = []
            for r in h2h.itertuples():
                xg = ""
                if ep is not None:
                    e = ep[ep["match_id"] == r.match_id].set_index("team")["xg_for"]
                    xg = f" · xG {e.get(r.home_team, 0):.2f}–{e.get(r.away_team, 0):.2f}"
                lines.append(f"{r.match_date}: {ui.esc(r.home_team)} {r.home_score}–{r.away_score} "
                             f"{ui.esc(r.away_team)}{xg}")
            st.markdown('<div class="ss-note"><b>Head to head in 2015/16:</b> ' + " &nbsp;|&nbsp; ".join(lines) +
                        "</div>", unsafe_allow_html=True)
        else:
            st.caption("Different leagues: they did not meet in 2015/16.")


GX, GY = 12, 8


def regain_map(diff):
    fig = pitch_figure(height=400)
    fig.update_xaxes(constrain="domain")
    fig.update_yaxes(constrain="domain")
    lim = float(np.abs(diff).max()) or 1.0
    fig.add_trace(go.Heatmap(
        x=(np.arange(GX) + 0.5) * 120 / GX, y=(np.arange(GY) + 0.5) * 80 / GY, z=diff.reshape(GY, GX),
        colorscale=DIVERGING, zmid=0, zmin=-lim, zmax=lim, xgap=1, ygap=1, opacity=0.9,
        colorbar=dict(thickness=10, len=0.8, outlinewidth=0, tickfont=dict(color=INK2, size=10)),
        hovertemplate="%{z:+.2f} regains per match vs the league's average team<extra></extra>"))
    fig.data = (fig.data[-1],) + fig.data[:-1]
    fig.update_shapes(layer="above")
    return fig


def set_piece_chart(me, lg):
    cats = [("corner_xg_per", "xG per corner taken"), ("corner_xg_per_against", "xG per corner faced"),
            ("free_kick_xg_per", "xG per free kick taken"), ("free_kick_xg_per_against", "xG per free kick faced")]
    y = [c[1] for c in cats][::-1]
    vals = [me[c[0]] / lg[c[0]] * 100 for c in cats][::-1]
    raw = [me[c[0]] for c in cats][::-1]
    colors = [BLUE if "taken" in lab else rgba(INK2, 0.6) for lab in y]
    fig = go.Figure(go.Bar(x=vals, y=y, orientation="h", marker_color=colors, marker_line_width=0, width=0.6,
                           text=[f"{r:.3f}" for r in raw], textposition="outside", cliponaxis=False,
                           textfont=dict(color=INK2, size=11),
                           hovertemplate="%{y}: index %{x:.0f} (100 = league average)<extra></extra>"))
    fig.add_vline(100, line=dict(color=INK, width=1.5, dash="dot"))
    fig.update_layout(xaxis=dict(title="index, 100 = league average (labels: raw xG)", range=[0, max(200, max(vals) * 1.2)]))
    return style_figure(fig, 300)


def defending_section(team, league_key):
    z, t, j = cl.regains()
    if z is None:
        return
    me = t[(t["team"] == team) & (t["league_key"] == league_key)]
    if me.empty:
        return
    me = me.iloc[0]
    lt = t[t["league_key"] == league_key]
    grid = lambda d: d.groupby("zone")["per_match"].sum().reindex(range(GX * GY), fill_value=0).to_numpy()  # noqa
    mine = grid(z[(z["team"] == team) & (z["league_key"] == league_key)])
    lgz = z[z["league_key"] == league_key]
    lg_avg = np.mean([grid(lgz[lgz["team"] == x]) for x in lt["team"]], axis=0)
    rank = int((lt["mean_x"] > me["mean_x"]).sum()) + 1
    cc = j["construct_check"]
    a, b = st.columns([1.25, 1])
    with a:
        with ui.panel(f"They win the ball {me['mean_x'] / 1.2:.0f} % of the way up the pitch on average "
                      f"({ui.ordinal(rank)} highest of {len(lt)}); {me['high_share'] * 100:.0f} % in the attacking third",
                      "Where their open-play possessions begin (a proxy for where they win the ball), per match, minus "
                      "the league's average team; blue = more than average. Attacking left → right. Check: teams that "
                      f"press more (lower PPDA) win it higher up, r = {cc['mean_regain_height_vs_ppda_r']:.2f} "
                      f"[{cc['ci95'][0]:.2f}, {cc['ci95'][1]:.2f}] over 80 teams.", key="op_regain"):
            st.plotly_chart(regain_map(mine - lg_avg), key="op_regain_fig")
    with b:
        lg = lt[["corner_xg_per", "corner_xg_per_against", "free_kick_xg_per", "free_kick_xg_per_against"]].mean()
        crank = int((lt["corner_xg_per"] > me["corner_xg_per"]).sum()) + 1
        with ui.panel(f"Corners: {me['corner_xg_per']:.3f} xG each ({ui.ordinal(crank)} of {len(lt)}); "
                      f"{me['corners_pm']:.1f} per match",
                      "xG of the possessions that started with their corners and free kicks, and with the opponents' "
                      "(faced), as an index of the league average. Blue = taken, grey = faced (lower is better).",
                      key="op_setp"):
            st.plotly_chart(set_piece_chart(me, lg), key="op_setp_fig")
            st.caption(f"Also: {me['high_shot_pm']:.2f} high regains per match led to a shot in the same possession.")


def render(ctx):
    title, q = "Opposition report", "How does this team play — and where can it be hurt?"
    if not cl.ready() or not cl.timeline_ready():
        ui.page_header(title, q)
        cl.missing_note()
        return
    ts, prof = cl.team_style(), cl.team_profiles()
    meta, shots = cl.timeline("meta"), cl.timeline("shots")
    ui.page_header(title, q, context=[cl.CONTEXT, "one page per team · 80 teams"], tag_keys=("sb", "stat"))
    ui.plain(ctx, "Pick any team from the four leagues. This page sums up its season: results and chances match by "
                  "match, where it shoots from and where it lets opponents shoot, how its chances start, how it "
                  "changes when it is losing or winning, and its most dangerous players.")
    teams = sorted(ts["team"])
    lg_of = ts.set_index("team")["league"]
    focus = ctx.get("team")
    if focus in teams:      # open on an opponent: the best-placed other team of the focus team's league
        lt = league_table(meta, ts.set_index("team").loc[focus, "league_key"])
        default = next(t for t in lt.index if t != focus)
    else:
        default = "Leicester City"
    with ui.toolbar("opponent"):
        c1, c2 = st.columns([1.2, 2])
        team = c1.selectbox("Team", teams, index=teams.index(default), key="op_team",
                            format_func=lambda t: f"{t} ({cl.LEAGUE_SHORT[lg_of[t]]})")
        kinds = c2.segmented_control("Shots shown", ORIGINS, default=ORIGINS, selection_mode="multi", key="op_kinds",
                                     help=ORIGIN_HELP)
    kinds = kinds or ORIGINS
    row = ts[ts["team"] == team].iloc[0]
    league, league_key = row["league"], row["league_key"]
    tab = league_table(meta, league_key)
    m = team_matches(meta, shots, team)
    lm = meta[meta["league_key"] == league_key]
    s = shots[shots["match_id"].isin(m["match_id"])].copy()
    s["origin"] = origin(s)
    s = s.merge(m[["match_id", "match_date", "opp"]], on="match_id")
    s_for = s[s["team"] == team]
    s_against = s[s["team"] != team]
    n = len(m)
    origin_for = (s_for.groupby("origin")["xg"].sum() / n).to_dict()
    origin_against = (s_against.groupby("origin")["xg"].sum() / n).to_dict()
    ls = shots[shots["match_id"].isin(lm["match_id"])].copy()
    ls["origin"] = origin(ls)
    lg_for = (ls.groupby("origin")["xg"].sum() / (2 * len(lm))).to_dict()
    sp_share = origin_for.get("Corner / free kick", 0) / max(sum(origin_for.values()), 1e-9)
    lg_sp_share = lg_for.get("Corner / free kick", 0) / max(sum(lg_for.values()), 1e-9)

    # league rank by xG difference per match
    mt = lm.set_index("match_id")
    home, away = ls["match_id"].map(mt["home_team"]), ls["match_id"].map(mt["away_team"])
    ls["conceding"] = np.where(ls["team"] == home, away, home)
    lt, lc = ls.groupby("team")["xg"].sum(), ls.groupby("conceding")["xg"].sum()
    xg_diff = ((lt - lc.reindex(lt.index).fillna(0)) / tab["played"].reindex(lt.index)).sort_values(ascending=False)
    rank = int(list(xg_diff.index).index(team)) + 1 if team in xg_diff.index else None

    gst, gs, lg_state = cl.game_state_table(), None, None
    if gst is not None:
        gs, lg_state = state_profile(gst, league_key, team)

    allp = cl.players()
    keyp = allp[(allp["team"] == team) & (allp["league_key"] == league_key)].copy()
    rp = cl.role_probs()
    if rp is not None:
        keyp = keyp.merge(rp[["league_key", "player_id", "predicted"]], on=["league_key", "player_id"], how="left")
    star = keyp[keyp["group"] != "GK"].sort_values("xt_p90", ascending=False).head(1)

    r = tab.loc[team]
    goals_shots = int(s_for["goal"].sum())
    xg_tot = float(s_for["xg"].sum())
    items = [
        ("Season", f"{ui.ordinal(int(r['pos']))} · {int(r['pts'])} points",
         f"{int(r['w'])}-{int(r['d'])}-{int(r['l'])}, goals {int(r['gf'])}–{int(r['ga'])} in {int(r['played'])} matches"
         + (" (3 Ligue 1 fixtures were never released)" if len(lm) < 380 else "")),
        ("Chances", f"{m['xg_for'].mean():.2f} xG for · {m['xg_against'].mean():.2f} against",
         f"per match; xG difference {ui.ordinal(rank)} of {len(xg_diff)} in the {league}. "
         f"Scored {goals_shots} from {xg_tot:.1f} xG ({goals_shots - xg_tot:+.1f})" if rank else ""),
        ("Corners and free kicks", f"{sp_share * 100:.0f} % of their xG",
         f"league average {lg_sp_share * 100:.0f} %; counter-attacks {origin_for.get('Counter-attack', 0):.2f} xG per "
         "match"),
    ]
    gsum = cl.game_state()
    typical = gsum["within_match"]["trailing_vs_level"]["share_diff"] * 100 if gsum else None
    if gs and gs.get("trailing", {}).get("minutes", 0) >= MIN_STATE and "level" in gs:
        d_tl = (gs["trailing"]["share"] - gs["level"]["share"]) * 100
        items.append(("When behind", f"{gs['trailing']['share'] * 100:.0f} % of the threat ({d_tl:+.0f} pts)",
                      f"vs {gs['level']['share'] * 100:.0f} % when level, over {gs['trailing']['minutes']:,} minutes "
                      "behind" + (f"; the typical team gains {typical:+.0f} points when it falls behind" if typical
                                  else "")))
    elif gs:
        items.append(("When behind", "rarely behind",
                      f"only {gs.get('trailing', {}).get('minutes', 0):,} minutes trailing all season — too few to judge"))
    if len(star):
        p = star.iloc[0]
        items.append(("Danger man", ui.esc(p["display_name"]),
                      f"{p['xt_p90']:.2f} xT per 90 (top of the team), {p['end_product_p90']:.2f} npxG+xA per 90"))
    ui.takeaways(items)
    take_md = [(lab, html.unescape(f"{h} — {d}")) for lab, h, d in items]

    best5 = (m["xg_for"] - m["xg_against"]).rolling(5).mean()
    with ui.panel(f"{ui.esc(team)}'s season match by match: best 5-match run +{best5.max():.2f} xG difference "
                  f"(ending {m.loc[best5.idxmax(), 'match_date']})" if best5.notna().any() else f"{ui.esc(team)}'s season",
                  "Blue bars = xG created, grey bars below zero = xG conceded, line = 5-match average xG difference. "
                  "Letters above = result.", key="op_season"):
        st.plotly_chart(season_chart(m), key="op_season_fig")

    sf, sa = s_for[s_for["origin"].isin(kinds)], s_against[s_against["origin"].isin(kinds)]
    in_box_f = float(((sf["x"] >= 102) & sf["y"].between(18, 62)).mean() * 100) if len(sf) else 0.0
    in_box_a = float(((sa["x"] >= 102) & sa["y"].between(18, 62)).mean() * 100) if len(sa) else 0.0
    a, b = st.columns(2)
    with a:
        with ui.panel(f"Their shots: {len(sf):,} shots, {sf['xg'].sum():.1f} xG, {in_box_f:.0f} % inside the box",
                      "Each circle is a shot, size = xG; stars are goals. Colour = how the possession began.",
                      key="op_shots_for"):
            st.plotly_chart(shot_map(sf), key="op_shots_for_fig")
    with b:
        with ui.panel(f"Shots they allow: {len(sa):,} shots, {sa['xg'].sum():.1f} xG, {in_box_a:.0f} % inside the box",
                      "Opponents' shots at this team's goal, same encoding.", key="op_shots_against"):
            st.plotly_chart(shot_map(sa), key="op_shots_against_fig")

    c, d = st.columns(2)
    with c:
        big = max(origin_for, key=lambda o: origin_for[o] - lg_for.get(o, 0)) if origin_for else ORIGINS[0]
        with ui.panel(f"Biggest edge over the league average: {big.lower()} "
                      f"({origin_for.get(big, 0):.2f} vs {lg_for.get(big, 0):.2f} xG per match)",
                      "xG per match by how the possession began; black tick = league average team (created).",
                      key="op_origin"):
            st.plotly_chart(origin_chart(origin_for, origin_against, lg_for), key="op_origin_fig")
    with d:
        if gs:
            tr = gs.get("trailing", {})
            head = (f"When behind, {ui.esc(team)} take {tr['share'] * 100:.0f} % of the threat"
                    if tr.get("minutes", 0) >= MIN_STATE else f"{ui.esc(team)} were rarely behind")
            note = (f" Across all four leagues, in the same match a team's share is {typical:+.0f} points higher when "
                    "behind than when level — consistent with the leading side sitting deeper (an association)."
                    if typical else "")
            with ui.panel(head, "Share of the match's xT gained by this team in each score state (grey = under "
                                f"{MIN_STATE} minutes, too few to judge); black line = all teams of the league; pooled "
                                f"over different opponents.{note}", key="op_state"):
                st.plotly_chart(state_chart(gs, lg_state), key="op_state_fig")

    matchup_section(team, league_key, ctx, ts)
    defending_section(team, league_key)

    from views.threat import threat_network
    e, f = st.columns([1.15, 1])
    with e:
        fig, edges, pos = threat_network(team, league_key)
        if len(edges):
            top = edges.iloc[0]
            head = (f"Most dangerous connection: {ui.esc(pos.loc[top['passer_id'], 'display_name'])} → "
                    f"{ui.esc(pos.loc[top['receiver_id'], 'display_name'])} ({top['xt']:.2f} xT)")
        else:
            head = "Threat network"
        with ui.panel(head, "The 12 players with most minutes at their average position on the ball; arrows = the "
                            "passing links that added most xT (completed open-play passes).", key="op_net"):
            st.plotly_chart(fig, key="op_net_fig")
    with f:
        with ui.panel("Key players", "≥ 900 minutes, by xT added per 90. Role = what the role model reads from the "
                                     "player's style (see Scout).", key="op_players"):
            kp = keyp.sort_values("xt_p90", ascending=False)
            view = kp[["display_name", "position"] + (["predicted"] if "predicted" in kp else []) +
                      ["minutes", "xt_p90", "end_product_p90"]].rename(columns={
                "display_name": "Player", "position": "Pos", "predicted": "Role", "minutes": "Min",
                "xt_p90": "xT/90", "end_product_p90": "npxG+xA/90"})
            st.dataframe(view, hide_index=True, height=420, column_config={
                "Min": st.column_config.NumberColumn(format="%.0f"),
                "xT/90": st.column_config.ProgressColumn(min_value=0, max_value=float(max(allp["xt_p90"].max(), 1e-6)),
                                                         format="%.3f"),
                "npxG+xA/90": st.column_config.NumberColumn(format="%.2f")})
    md = report_md(team, league, tab, m, take_md, origin_for, gs, kp.head(12), league_key)
    st.download_button("Download this report (Markdown)", md.encode("utf-8"),
                       file_name=f"squadsync_opposition_{team.replace(' ', '_')}.md", mime="text/markdown",
                       icon=":material/download:", key="op_dl")
    ui.limitation("Event data only: positions are where players had the ball, never off-ball movement. xG is "
                  "StatsBomb's model. 'How the possession began' is StatsBomb's play pattern, not a judgement of the "
                  "move. Score-state differences are associations (they also reflect the minute and the opponent), "
                  "not the effect of a goal. League position uses points, goal difference and goals; the official "
                  "tie-breakers of La Liga and Serie A use head-to-head results. 2015/16 only.")
