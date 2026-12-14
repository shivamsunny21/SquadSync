"""Club seasons: any Premier League club from 2015/16 to the current season (football-data.co.uk, match level),
and which of its numbers are skill and which are noise."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import AXIS, BLUE, GRID, INK, INK2, MUTED, ORANGE, rgba, style_figure

DIR = "club_seasons/"


def _short(season):
    return season[2:]          # "2015/16" -> "15/16"


def season_chart(me, mkt_ok=True):
    x = [_short(s) for s in me["season"]]
    cur = ~me["complete"].to_numpy()
    fig = go.Figure(go.Bar(
        x=x, y=me["ppg"], name="points per game", marker_line_width=0, width=0.62,
        marker_color=[rgba(BLUE, 0.45) if c else BLUE for c in cur],
        customdata=np.stack([me["season"], me["Pts"], me["P"], me["W"], me["D"], me["L"], me["pos"]], axis=1),
        hovertemplate="%{customdata[0]}: %{customdata[1]} pts from %{customdata[2]} (%{customdata[3]}-"
                      "%{customdata[4]}-%{customdata[5]}), %{customdata[6]}. place<br>%{y:.2f} per game<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=[3.12] * len(x), mode="text", showlegend=False, hoverinfo="skip",
                             text=[f"{ui.ordinal(p)}{'*' if c else ''}" for p, c in zip(me["pos"], cur)],
                             textfont=dict(color=INK, size=11)))
    if mkt_ok:
        fig.add_trace(go.Scatter(x=x, y=me["mkt_ppg"], mode="markers", name="market expectation",
                                 marker=dict(symbol="diamond", size=10, color=ORANGE, line=dict(color=INK, width=1)),
                                 hovertemplate="market expected %{y:.2f} points per game<extra></extra>"))
    fig.update_layout(yaxis=dict(title="points per game", range=[0, 3.3], tickvals=[0, 0.5, 1, 1.5, 2, 2.5, 3]),
                      xaxis_title="season (top row: final position; * = in progress)",
                      legend=dict(orientation="h", y=1.1, x=1, xanchor="right"), bargap=0.3)
    return style_figure(fig, 340)


def share_chart(me, league):
    x = [_short(s) for s in me["season"]]
    band = league.groupby("season")["sotr"].agg(["min", "max", "median"]).reindex(me["season"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x + x[::-1], y=list(band["max"] * 100) + list(band["min"][::-1] * 100),
                             fill="toself", fillcolor=rgba(INK2, 0.10), line=dict(width=0), hoverinfo="skip",
                             name="range of the 20 clubs (SoT share)"))
    fig.add_hline(50, line=dict(color=AXIS, width=1, dash="dot"))
    fig.add_trace(go.Scatter(x=x, y=me["tsr"] * 100, mode="lines+markers", name="shot share",
                             line=dict(color=rgba(BLUE, 0.55), width=2, dash="dot"), marker=dict(size=6),
                             hovertemplate="shot share %{y:.1f} %<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=me["sotr"] * 100, mode="lines+markers", name="shots-on-target share",
                             line=dict(color=BLUE, width=2.5), marker=dict(size=8),
                             hovertemplate="shots-on-target share %{y:.1f} %<extra></extra>"))
    fig.update_layout(yaxis=dict(title="% of the match's shots", range=[20, 80]), xaxis_title="season",
                      legend=dict(orientation="h", y=1.1, x=1, xanchor="right"))
    return style_figure(fig, 340)


def for_against_chart(me):
    x = [_short(s) for s in me["season"]]
    fig = go.Figure()
    for col, name, color, dash in (("GF_pm", "goals scored", BLUE, "solid"), ("GA_pm", "goals conceded", ORANGE, "solid"),
                                   ("sot_for_pm", "shots on target", BLUE, "dot"),
                                   ("sot_against_pm", "shots on target faced", ORANGE, "dot")):
        fig.add_trace(go.Scatter(x=x, y=me[col], mode="lines+markers", name=name,
                                 line=dict(color=color, width=2.5 if dash == "solid" else 1.8, dash=dash),
                                 marker=dict(size=7 if dash == "solid" else 5),
                                 hovertemplate=f"{name}: %{{y:.2f}} per match<extra></extra>"))
    fig.update_layout(yaxis=dict(title="per match", rangemode="tozero"), xaxis_title="season",
                      legend=dict(orientation="h", y=1.12, x=1, xanchor="right"))
    return style_figure(fig, 340)


def pdo_chart(me):
    x = [_short(s) for s in me["season"]]
    d = me["pdo"] - 100
    fig = go.Figure(go.Bar(
        x=x, y=d, base=100, marker_line_width=0, width=0.6,
        marker_color=[BLUE if v >= 0 else ORANGE for v in d],
        customdata=np.stack([me["conversion"] * 100, me["save"] * 100], axis=1),
        hovertemplate="PDO %{y:.1f}<br>goals per shot on target %{customdata[0]:.1f} %<br>save rate "
                      "%{customdata[1]:.1f} %<extra></extra>"))
    fig.add_hline(100, line=dict(color=INK2, width=1.5))
    lim = max(16.0, float(d.abs().max()) + 2)
    fig.update_layout(yaxis=dict(title="PDO (100 = league average)", range=[100 - lim, 100 + lim]),
                      xaxis_title="season", showlegend=False)
    return style_figure(fig, 300)


def checks_chart(res, kind):
    d = res["repeatability"] if kind == "rep" else res["predict_second_half_ppg"]
    keys = sorted(d, key=lambda k: d[k]["r"])
    base = d["ppg"]["r"] if kind == "pred" else None
    col = [MUTED if k == "ppg" else ORANGE if k in ("conversion", "save", "pdo") else BLUE for k in keys]
    fig = go.Figure(go.Scatter(
        x=[d[k]["r"] for k in keys], y=[d[k]["label"] for k in keys], mode="markers",
        marker=dict(size=12, color=col),
        error_x=dict(type="data", symmetric=False, color=INK2, thickness=1.5, width=0,
                     array=[d[k]["ci95"][1] - d[k]["r"] for k in keys],
                     arrayminus=[d[k]["r"] - d[k]["ci95"][0] for k in keys]),
        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    if base is not None:
        fig.add_vline(base, line=dict(color=GRID, dash="dot"))
    fig.update_layout(xaxis=dict(title="first half vs second half of the season (r, 95 % CI)" if kind == "rep" else
                                 "correlation with second-half points per game (r, 95 % CI)", range=[0, 1]),
                      yaxis_title=None)
    return style_figure(fig, 320)


def match_log(tr, team, season):
    m = tr[(tr["team"] == team) & (tr["season"] == season)].sort_values("date")
    return pd.DataFrame({
        "Date": m["date"], "Opponent": m["opponent"], "Venue": m["venue"],
        "Score": m["goals_for"].astype(int).astype(str) + "–" + m["goals_against"].astype(int).astype(str),
        "Pts": m["points"].astype(int), "Shots": m["shots_for"].astype(int).astype(str) + "–" +
        m["shots_against"].astype(int).astype(str),
        "On target": m["shots_on_target_for"].astype(int).astype(str) + "–" +
        m["shots_on_target_against"].astype(int).astype(str),
        "xG (site)": m["xg_for"].round(2).astype(str) + "–" + m["xg_against"].round(2).astype(str),
        "Market win %": (m["market_p_win"] * 100).round(0)})


def render(ctx):
    title, q = "Club seasons", "How has a club changed since 2015/16 — and which of its numbers can you trust?"
    st_tab, res, tr = da.match_outcome(DIR + "season_table.csv"), da.match_outcome(DIR + "club_seasons.json"), \
        da.team_results()
    if st_tab is None or res is None or tr is None:
        ui.page_header(title, q)
        st.info("Build the inputs first (football-data.co.uk, kept local): `python -m src.data.football_data_uk`, then "
                "`python -m src.models.match_outcome.club_seasons`.", icon=":material/build:")
        return
    seasons, cur_season = res["seasons"], res["current_season"]
    ui.page_header(title, q, context=["football-data.co.uk results · local use only",
                                      f"<b>{len(seasons)}</b> seasons, {seasons[0]} → {seasons[-1]}",
                                      f"results through {res['latest_match_date']}"], tag_keys=("fd", "stat"))
    ui.plain(ctx, "Every Premier League match since 2015/16: results, shots, shots on target and the bookmakers' "
                  "pre-match odds. For any club you see each season's points, how much of the shooting it did, how "
                  "well it finished and saved, and whether it beat what the market expected. The two charts at the "
                  "bottom test which numbers are skill (they repeat) and which are mostly luck.")
    teams = sorted(st_tab["team"].unique())
    focus = ctx.get("team")
    default = focus if focus in teams else "Arsenal" if "Arsenal" in teams else teams[0]
    with ui.toolbar("seasons"):
        c1, c2 = st.columns([1.2, 2])
        team = c1.selectbox("Club", teams, index=teams.index(default), key="cs_team",
                            help="Every club that played a Premier League season since 2015/16.")
        c2.markdown('<p class="ss-side-label">Match-level data only</p>Results, shots, shots on target, odds. No '
                    'players, passes or locations; xG only for the current season, from an unnamed provider.',
                    unsafe_allow_html=True)
    me = st_tab[st_tab["team"] == team].sort_values("season").reset_index(drop=True)
    full = me[me["complete"]]
    league_full = st_tab[st_tab["complete"]]
    rep, pred = res["repeatability"], res["predict_second_half_ppg"]

    items = []
    now = me[me["season"] == cur_season]
    if len(now):
        n = now.iloc[0]
        items.append((f"{cur_season} so far", f"{ui.ordinal(n['pos'])} · {n['Pts']} pts from {n['P']}",
                      f"{n['ppg']:.2f} per game; xG {n['xg_for_pm']:.2f}–{n['xg_against_pm']:.2f} per match (site's "
                      "figure)" if pd.notna(n["xg_for_pm"]) else f"{n['ppg']:.2f} per game"))
    if len(full):
        b = full.loc[full["Pts"].idxmax()]
        items.append((f"Best of {len(full)} full seasons", f"{b['season']} · {b['Pts']} pts",
                      f"{ui.ordinal(b['pos'])} place; top four in {int((full['pos'] <= 4).sum())} of {len(full)} "
                      f"seasons"))
        s0, s1 = me.iloc[0], me.iloc[-1]
        items.append(("Shots-on-target share", f"{s0['sotr'] * 100:.0f} % → {s1['sotr'] * 100:.0f} %",
                      f"{s0['season']} → {s1['season']}; repeats within a season (r {rep['sotr']['r']:.2f}), so it "
                      "measures the team, not luck"))
        tot = full["pts_minus_market"].sum()
        items.append(("Versus the bookmakers", f"{tot:+.0f} pts over {len(full)} seasons",
                      f"above the market's pre-match expectation in {int((full['pts_minus_market'] > 0).sum())} of "
                      f"{len(full)} seasons"))
    items.append(("What predicts the run-in", f"SoT share r {pred['sotr']['r']:.2f} vs points {pred['ppg']['r']:.2f}",
                  f"all clubs, first 19 games → last 19: gap {pred['sotr']['minus_ppg_r']:+.3f} "
                  f"[{pred['sotr']['minus_ppg_ci95'][0]:+.3f}, {pred['sotr']['minus_ppg_ci95'][1]:+.3f}]"))
    ui.takeaways(items)

    a, b = st.columns(2)
    with a:
        best = full.loc[full["ppg"].idxmax()] if len(full) else me.iloc[-1]
        with ui.panel(f"{ui.esc(team)}: points per game by season, best {best['season']} ({best['ppg']:.2f})",
                      "Bars = points per game, label = final position (the season in progress: position now, "
                      "lighter bar). Orange diamonds = the market's expectation: 3 × P(win) + P(draw) from the "
                      "average pre-match odds, per game.", key="cs_season"):
            st.plotly_chart(season_chart(me), key="cs_season_fig")
    with b:
        with ui.panel(f"Share of the shots on target: {me.iloc[0]['sotr'] * 100:.0f} % in {me.iloc[0]['season']}, "
                      f"{me.iloc[-1]['sotr'] * 100:.0f} % in {me.iloc[-1]['season']}",
                      "Share of all shots (dotted) and of shots on target (solid) in the club's matches; grey band = "
                      "range of the 20 clubs that season; 50 % = even.", key="cs_share"):
            st.plotly_chart(share_chart(me, st_tab), key="cs_share_fig")
    c, d = st.columns(2)
    with c:
        with ui.panel(f"Conceding: {me.iloc[0]['GA_pm']:.2f} goals per match in {me.iloc[0]['season']}, "
                      f"{me.iloc[-1]['GA_pm']:.2f} in {me.iloc[-1]['season']}",
                      "Goals (solid) and shots on target (dotted), scored in blue and conceded in orange, per match.",
                      key="cs_fa"):
            st.plotly_chart(for_against_chart(me), key="cs_fa_fig")
    with d:
        with ui.panel("Finishing and goalkeeping (PDO): the noisy part",
                      f"PDO = goals per shot on target + share of shots on target faced that were kept out, × 100 "
                      f"(league average 100). Across all clubs it barely repeats from one half of a season to the "
                      f"next (r {rep['pdo']['r']:.2f}), so a high PDO is weak evidence of skill. Hover for both parts.",
                      key="cs_pdo"):
            st.plotly_chart(pdo_chart(me), key="cs_pdo_fig")

    e, f = st.columns(2)
    with e:
        with ui.panel("Which numbers repeat? Shot shares yes, finishing and saves hardly",
                      f"All {res['n_club_seasons_in_halves_test']} complete club-seasons: each number in a club's "
                      "first 19 matches vs its last 19. Orange = finishing / goalkeeping proxies. 95 % CIs from "
                      f"{res['n_boot']:,} bootstrap resamples of club-seasons.", key="cs_rep"):
            st.plotly_chart(checks_chart(res, "rep"), key="cs_rep_fig")
    with f:
        sig = [k for k, v in pred.items() if k != "ppg" and v["minus_ppg_ci95"][0] > 0]
        names = " and ".join(pred[k]["label"] for k in sig) if sig else "nothing"
        with ui.panel(f"Predicting the last 19 games: {names} beat{'s' if len(sig) == 1 else ''} the points table",
                      "First-half numbers vs second-half points per game; dotted line = first-half points. A gap "
                      "counts only if its paired 95 % CI excludes 0: " + ", ".join(
                          f"{pred[k]['label']} {pred[k]['minus_ppg_r']:+.3f} [{pred[k]['minus_ppg_ci95'][0]:+.3f}, "
                          f"{pred[k]['minus_ppg_ci95'][1]:+.3f}]" for k in pred if k != "ppg") + ".", key="cs_pred"):
            st.plotly_chart(checks_chart(res, "pred"), key="cs_pred_fig")

    with ui.details(f"{team} in {cur_season}: match by match"):
        st.dataframe(match_log(tr, team, cur_season), hide_index=True,
                     column_config={"Market win %": st.column_config.NumberColumn(format="%.0f")})
    with ui.details(f"{team}: all seasons"):
        view = me[["season", "P", "W", "D", "L", "Pts", "GF", "GA", "GD", "pos", "mkt_xpts", "pts_minus_market",
                   "tsr", "sotr", "conversion", "save", "pdo"]].rename(columns={
            "season": "Season", "pos": "Pos", "mkt_xpts": "Market xPts", "pts_minus_market": "Pts − market",
            "tsr": "Shot share", "sotr": "SoT share", "conversion": "Goals / SoT", "save": "Save rate", "pdo": "PDO"})
        st.dataframe(view, hide_index=True, column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in ("Market xPts", "Pts − market", "Shot share",
                                                                      "SoT share", "Goals / SoT", "Save rate")} |
            {"PDO": st.column_config.NumberColumn(format="%.1f")})
        st.download_button("Download (CSV, for local use)", view.round(4).to_csv(index=False).encode("utf-8"),
                           file_name=f"squadsync_seasons_{team.replace(' ', '_')}.csv", mime="text/csv",
                           icon=":material/download:", key="cs_dl")
    ui.limitation("football-data.co.uk, match level: results, shots, shots on target, corners, cards and average "
                  "pre-match odds. No players, passes or locations, so nothing here is about tactics or individuals. "
                  "Positions: points, then goal difference, then goals. The save rate also absorbs blocks and own "
                  "goals. The current season's xG comes from the site, provider not stated; it is not comparable "
                  "with StatsBomb xG. The source is 'All Rights Reserved': data and derived tables stay on this "
                  "computer and are not committed.")
