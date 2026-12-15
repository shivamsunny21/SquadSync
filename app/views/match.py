"""Match centre: any of the 1,517 matches of the four 2015/16 leagues — score, chances, win probabilities from
the chances, momentum, xG race, both teams' shots and the players who moved the ball into danger."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.data.multi_league import LEAGUE_NAMES
from src.viz.pitch import BLUE, INK, INK2, ORANGE, pitch_figure, rgba, style_figure

KEY = {v: k for k, v in LEAGUE_NAMES.items()}
ALL = "All teams"


def scoreboard(m, xg_h, xg_a, probs):
    pw, pd_, pl = probs
    seg = lambda w, c, t: (f'<div style="width:{w * 100:.1f}%;background:{c};padding:.18rem 0;text-align:center;'  # noqa
                           f'font-size:.78rem;color:#0e1117;font-weight:600;white-space:nowrap;overflow:hidden">'
                           f'{t if w > 0.07 else ""}</div>')
    bar = (seg(pw, BLUE, f"{m['home_team']} {pw * 100:.0f}%") + seg(pd_, rgba(INK2, 0.75), f"draw {pd_ * 100:.0f}%")
           + seg(pl, ORANGE, f"{m['away_team']} {pl * 100:.0f}%")) if probs[0] is not None else ""
    side = lambda team, xg, align: (f'<div style="flex:1;text-align:{align}"><div style="font-size:1.45rem;'  # noqa
                                    f'font-weight:650;color:var(--ss-ink)">{ui.esc(team)}</div><div style="color:'
                                    f'var(--ss-ink-2);font-size:.95rem">xG {xg:.2f}</div></div>')
    st.markdown(
        f'<div style="border:1px solid #232a33;border-radius:12px;padding:1rem 1.2rem .9rem;margin:.2rem 0 .8rem;'
        f'background:#161b22"><div style="display:flex;align-items:center;gap:1.6rem">'
        f'{side(m["home_team"], xg_h, "right")}<div style="font-size:2.8rem;font-weight:700;color:var(--ss-ink);'
        f'letter-spacing:.04em">{int(m["home_score"])} – {int(m["away_score"])}</div>'
        f'{side(m["away_team"], xg_a, "left")}</div>'
        f'<div style="color:var(--ss-ink-2);font-size:.8rem;text-align:center;margin:.35rem 0 .5rem">'
        f'{ui.esc(m["league"])} · {m["match_date"]} · how often each result follows from these chances '
        f'(every shot an independent chance = its xG)</div>'
        f'<div style="display:flex;border-radius:6px;overflow:hidden">{bar}</div></div>', unsafe_allow_html=True)


def both_shots(s, home, away):
    """One pitch: home attacking right, away attacking left (mirrored)."""
    fig = pitch_figure(height=470)
    fig.update_xaxes(constrain="domain")       # keep the pitch's ranges; centre it in a wide panel
    fig.update_yaxes(constrain="domain")
    for team, col, mirror in ((home, BLUE, False), (away, ORANGE, True)):
        d = s[s["team"] == team]
        for goal in (False, True):
            g = d[d["goal"].astype(bool) == goal]
            if g.empty:
                continue
            x = 120 - g["x"] if mirror else g["x"]
            y = 80 - g["y"] if mirror else g["y"]
            fig.add_trace(go.Scatter(
                x=x, y=y, mode="markers", name=team, legendgroup=team, showlegend=not goal,
                marker=dict(size=(9 if goal else 6) + 26 * np.sqrt(g["xg"].clip(0, 1)),
                            symbol="star" if goal else "circle",
                            color=col if goal else rgba(col, 0.35), line=dict(color=INK if goal else col, width=1.2)),
                customdata=np.stack([g["display_name"], g["xg"], g["origin"]], axis=1),
                hovertemplate="<b>%{customdata[0]}</b><br>xG %{customdata[1]:.2f} · %{customdata[2]}"
                              f"{' · GOAL' if goal else ''}<extra></extra>"))
    return fig


def player_bars(pp, home):
    pp = pp.sort_values("xt", ascending=True)
    fig = go.Figure(go.Bar(
        x=pp["xt"], y=pp["display_name"], orientation="h", marker_line_width=0, width=0.66,
        marker_color=[BLUE if t == home else ORANGE for t in pp["team"]],
        text=[f"{v:.2f}" for v in pp["xt"]], textposition="outside", cliponaxis=False,
        textfont=dict(color=INK2, size=11),
        customdata=np.stack([pp["team"], pp["minutes"], pp["npxg"], pp["xa"]], axis=1),
        hovertemplate="<b>%{y}</b> (%{customdata[0]})<br>xT added %{x:.2f} in %{customdata[1]:.0f} min<br>"
                      "npxG %{customdata[2]:.2f} · xA %{customdata[3]:.2f}<extra></extra>"))
    fig.update_layout(xaxis_title="xT added (open-play passes and carries)", showlegend=False)
    return style_figure(fig, 380)


def match_md(m, xg_h, xg_a, probs, g, s, pp, lead):
    """Plain Markdown match report (no HTML), built from the same numbers as the page."""
    home, away = m["home_team"], m["away_team"]
    lines = [f"# {home} {int(m['home_score'])}-{int(m['away_score'])} {away}", "",
             f"{m['league']} 2015/16 · {m['match_date']} · source: StatsBomb Open Data (events), SquadSync.", "",
             f"* xG: {home} {xg_h:.2f}, {away} {xg_a:.2f} (StatsBomb xG, penalties included).",
             f"* Shots: {home} {int((s['team'] == home).sum())}, {away} {int((s['team'] == away).sum())}."]
    if probs[0] is not None:
        lines.append(f"* With these chances (each shot an independent chance = its xG): {home} win {probs[0] * 100:.0f} %, "
                     f"draw {probs[1] * 100:.0f} %, {away} win {probs[2] * 100:.0f} %. A description, not a forecast.")
    if lead:
        lines.append(f"* Playing minutes in front: {home} {lead[home]}, {away} {lead[away]}.")
    if len(g):
        lines += ["", "## Goals", "", "| Minute | Team | Scorer | Type |", "|---|---|---|---|"]
        lines += [f"| {x.clock} | {x.team} | {x.display_name} | {x.kind} |" for x in g.itertuples()]
    if len(pp):
        lines += ["", "## Most threat added (xT, completed open-play passes and carries)", "",
                  "| Player | Team | Min | xT | npxG | xA |", "|---|---|---|---|---|---|"]
        lines += [f"| {x.display_name} | {x.team} | {x.minutes:.0f} | {x.xt:.2f} | {x.npxg:.2f} | {x.xa:.2f} |"
                  for x in pp.nlargest(10, "xt").itertuples()]
    lines += ["", "## Shots", "", "| Playing minute | Team | Player | xG | Goal | Possession began |",
              "|---|---|---|---|---|---|"]
    lines += [f"| {x.elapsed:.0f} | {x.team} | {x.display_name} | {x.xg:.2f} | {'yes' if x.goal else ''} | {x.origin} |"
              for x in s.sort_values("elapsed").itertuples()]
    return "\n".join(lines) + "\n"


def render(ctx):
    title, q = "Match centre", "What really happened in this match?"
    if not cl.timeline_ready():
        ui.page_header(title, q)
        cl.missing_note()
        return
    from views.opponent import origin
    from views.threat import momentum_chart, xg_race   # the same charts as the Expected threat page
    meta, th, shots, goals = (cl.timeline(n) for n in ("meta", "threat", "shots", "goals"))
    ui.page_header(title, q, context=[cl.CONTEXT, f"<b>{len(meta):,}</b> matches"], tag_keys=("sb", "stat"))
    ui.plain(ctx, "Pick any match from the four leagues. You see the score next to the quality of the chances each "
                  "team created (xG), how often a match with these chances ends each way, how the chances added up "
                  "and every shot. Momentum minute by minute and the most dangerous players are under More.")
    ts = cl.team_style()
    focus = ctx.get("team")
    lg_default = ts.set_index("team")["league"].get(focus, "Premier League")
    xg_tot = shots.groupby("match_id")["xg"].sum()
    with ui.toolbar("match"):
        c1, c2, c3 = st.columns([1.5, 1.1, 2.2])
        league = c1.segmented_control("League", cl.LEAGUES, default=lg_default, key="mc_league") or lg_default
        lk = KEY[league]
        lm = meta[meta["league_key"] == lk]
        teams = [ALL] + sorted(set(lm["home_team"]) | set(lm["away_team"]))
        team = c2.selectbox("Team", teams, index=teams.index(focus) if focus in teams else 0, key=f"mc_team_{lk}")
        sel = lm if team == ALL else lm[(lm["home_team"] == team) | (lm["away_team"] == team)]
        ids = sel["match_id"].tolist()
        labels = {r.match_id: f"{r.match_date} · {r.home_team} {r.home_score}–{r.away_score} {r.away_team}"
                  for r in sel.itertuples()}
        default = int(xg_tot.reindex(ids).fillna(0).idxmax())
        mid = c3.selectbox("Match", ids, index=ids.index(default), format_func=labels.get, key=f"mc_match_{lk}_{team}",
                           help="Defaults to the match with the most combined xG.")
    m = meta[meta["match_id"] == mid].iloc[0]
    home, away = m["home_team"], m["away_team"]
    s = shots[shots["match_id"] == mid].copy()
    s["origin"] = origin(s)
    g = goals[goals["match_id"] == mid].sort_values("elapsed")
    t = th[th["match_id"] == mid]
    xg_h, xg_a = (float(s.loc[s["team"] == x, "xg"].sum()) for x in (home, away))
    ep = cl.expected_points_table()
    probs = (None, None, None)
    if ep is not None:
        e = ep[(ep["match_id"] == mid) & (ep["team"] == home)]
        if len(e):
            probs = tuple(float(e.iloc[0][c]) for c in ("p_win", "p_draw", "p_loss"))
    scoreboard(m, xg_h, xg_a, probs)

    # players: xT added in this match, team from the season table restricted to the two sides
    pmatch = cl.player_matches()
    sp = cl.player_spots()
    pp = pd.DataFrame()
    if pmatch is not None and sp is not None:
        pp = pmatch[pmatch["match_id"] == mid].merge(
            sp[(sp["league_key"] == lk) & sp["team"].isin([home, away])][["player_id", "team", "display_name"]]
            .drop_duplicates("player_id"), on="player_id")
    gst = cl.game_state_table()
    lead = {}
    if gst is not None:
        gm = gst[gst["match_id"] == mid]
        lead = {x: int(gm.loc[(gm["team"] == x) & (gm["state"] == "leading"), "minutes"].sum()) for x in (home, away)}
    best = s.loc[s["xg"].idxmax()] if len(s) else None
    hs, as_ = int(m["home_score"]), int(m["away_score"])
    xg_lead = home if xg_h >= xg_a else away
    share = max(xg_h, xg_a) / max(xg_h + xg_a, 1e-9)
    res_lead = home if hs > as_ else away if as_ > hs else None
    fan = ui.is_fan()
    items = [
        ("Better chances" if fan else "Chances",
         f"{ui.esc(xg_lead)} had {share * 100:.0f} % of the {'chance quality (xG)' if fan else 'xG'}",
         ("and won" if res_lead == xg_lead else "but drew" if res_lead is None else "but lost") +
         f" · {len(s[s['team'] == home])} shots to {len(s[s['team'] == away])}"),
    ]
    if probs[0] is not None:
        actual = probs[0] if hs > as_ else probs[1] if hs == as_ else probs[2]
        items.append(("How likely was this result?", f"{actual * 100:.0f} %",
                      "of matches with these chances end this way (home win / draw / away win as played)"))
    if best is not None:
        items.append(("Biggest chance", f"{ui.esc(best['display_name'])} · xG {best['xg']:.2f}",
                      f"{ui.esc(best['team'])}, {best['origin'].lower()} — {'scored' if best['goal'] else 'missed'}"))
    if len(pp):
        top = pp.loc[pp["xt"].idxmax()]
        if fan:
            items.append(("Most dangerous on the ball", f"{ui.esc(top['display_name'])}",
                          f"{ui.esc(top['team'])}: his passes and carries moved the ball into danger most"))
        else:
            items.append(("Most threat added", f"{ui.esc(top['display_name'])} {top['xt']:.2f} xT",
                          f"{ui.esc(top['team'])}, completed open-play passes and carries"))
    if lead:
        items.append(("Time in front", f"{ui.esc(home)} {lead[home]}′ · {ui.esc(away)} {lead[away]}′",
                      "playing minutes leading (stoppage time included)"))
    ui.takeaways(items)

    xt_h, xt_a = (float(t.loc[t["team"] == x, "xt_pos"].sum()) for x in (home, away))

    def momentum():
        with ui.panel(f"{ui.esc(home if xt_h >= xt_a else away)} gained {max(xt_h, xt_a) / max(xt_h + xt_a, 1e-9) * 100:.0f} % "
                      "of the match's threat",
                      f"xT gained per 3 minutes — {ui.esc(home)} up (blue), {ui.esc(away)} down (orange); dotted lines "
                      "= goals.", key="mc_mom"):
            st.plotly_chart(momentum_chart(t, g, m, home, away), key="mc_mom_fig")

    def race_panel():
        with ui.panel(f"xG race: {xg_h:.2f} – {xg_a:.2f}",
                      "How the chances added up during the match; circles = shots (bigger = better chance), stars = "
                      "goals." if fan else "Cumulative StatsBomb xG; circles = shots (size = xG), stars = goals.",
                      key="mc_race"):
            st.plotly_chart(xg_race(s, g, m, home, away), key="mc_race_fig")

    def shots_panel():
        with ui.panel(f"Every shot: {ui.esc(home)} attack right, {ui.esc(away)} attack left",
                      "Size = xG, stars = goals; hover for the shooter, xG and how the possession began.",
                      key="mc_shots"):
            st.plotly_chart(both_shots(s, home, away), key="mc_shots_fig")

    def players_panel():
        if len(pp):
            topn = pp.nlargest(10, "xt")
            with ui.panel(f"Who moved the ball into danger: {ui.esc(topn.iloc[0]['display_name'])} led",
                          "The 10 players with the most xT added in this match; blue = home, orange = away.",
                          key="mc_players"):
                st.plotly_chart(player_bars(topn, home), key="mc_players_fig")

    def tables():
        with ui.details("Goals and shots"):
            if len(g):
                st.dataframe(g[["clock", "team", "display_name", "kind"]].rename(columns={
                    "clock": "Minute", "team": "Team", "display_name": "Scorer", "kind": "Type"}), hide_index=True)
            st.dataframe(s.sort_values("elapsed")[["team", "display_name", "xg", "goal", "origin", "under_pressure"]]
                         .rename(columns={"team": "Team", "display_name": "Player", "xg": "xG", "goal": "Goal",
                                          "origin": "Possession began", "under_pressure": "Under pressure"}),
                         hide_index=True, column_config={"xG": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("Download match report (Markdown)",
                           match_md(m, xg_h, xg_a, probs, g, s, pp, lead).encode("utf-8"),
                           file_name=f"squadsync_match_{mid}.md", mime="text/markdown", icon=":material/download:",
                           key="mc_dl")

    if fan:                 # the story of the match first; the rest one click away
        a, b = st.columns([1, 1.2])
        with a:
            race_panel()
        with b:
            shots_panel()
        box = ui.more("More from this match: momentum, the most dangerous players, every shot as a table", "mc_more")
        if box is not None:
            with box:
                c, d = st.columns(2)
                with c:
                    momentum()
                with d:
                    players_panel()
                tables()
    else:
        a, b = st.columns(2)
        with a:
            momentum()
        with b:
            race_panel()
        c, d = st.columns([1.35, 1])
        with c:
            shots_panel()
        with d:
            players_panel()
        tables()
    ui.limitation("Event data: StatsBomb xG for shots, xT for completed open-play passes and carries. The result "
                  "probabilities treat each shot as an independent chance with probability = its xG and describe "
                  "this match's chances; they are not a pre-match forecast. Time axis = playing time with stoppage "
                  "time included. 2015/16 only.")
