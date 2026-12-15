"""Club seasons: any club of the big five leagues from 2015/16 to the current season (football-data.co.uk, match
level), and which of its numbers are skill and which are noise."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import AXIS, BLUE, GRID, INK, INK2, MUTED, ORANGE, rgba, style_figure

DIR = "club_seasons/"
LEAGUE_NAMES = da.LEAGUE_NAMES


def _short(season):
    return season[2:]          # "2015/16" -> "15/16"


def season_chart(me, mkt_ok=True):
    x = [_short(s) for s in me["season"]]
    cur = ~me["complete"].to_numpy()
    stopped = me["curtailed"].to_numpy(bool) if "curtailed" in me else np.zeros(len(me), bool)
    mark = ["†" if s else "*" if c else "" for c, s in zip(cur, stopped)]
    fig = go.Figure(go.Bar(
        x=x, y=me["ppg"], name="points per game", marker_line_width=0, width=0.62,
        marker_color=[rgba(BLUE, 0.45) if c else BLUE for c in cur],
        customdata=np.stack([me["season"], me["Pts"], me["P"], me["W"], me["D"], me["L"], me["pos"]], axis=1),
        hovertemplate="%{customdata[0]}: %{customdata[1]} pts from %{customdata[2]} (%{customdata[3]}-"
                      "%{customdata[4]}-%{customdata[5]}), %{customdata[6]}. place<br>%{y:.2f} per game<extra></extra>"))
    fig.add_trace(go.Scatter(x=x, y=[3.12] * len(x), mode="text", showlegend=False, hoverinfo="skip",
                             text=[f"{ui.ordinal(p)}{m}" for p, m in zip(me["pos"], mark)],
                             textfont=dict(color=INK, size=11)))
    if mkt_ok:
        fig.add_trace(go.Scatter(x=x, y=me["mkt_ppg"], mode="markers", name="market expectation",
                                 marker=dict(symbol="diamond", size=10, color=ORANGE, line=dict(color=INK, width=1)),
                                 hovertemplate="market expected %{y:.2f} points per game<extra></extra>"))
    fig.update_layout(yaxis=dict(title="points per game", range=[0, 3.3], tickvals=[0, 0.5, 1, 1.5, 2, 2.5, 3]),
                      xaxis_title="season (top row: final position; * = in progress"
                                  + ("; † = stopped early)" if stopped.any() else ")"),
                      legend=dict(orientation="h", y=1.1, x=1, xanchor="right"), bargap=0.3)
    return style_figure(fig, 340)


def share_chart(me, league):
    x = [_short(s) for s in me["season"]]
    band = league.groupby("season")["sotr"].agg(["min", "max", "median"]).reindex(me["season"])
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x + x[::-1], y=list(band["max"] * 100) + list(band["min"][::-1] * 100),
                             fill="toself", fillcolor=rgba(INK2, 0.10), line=dict(width=0), hoverinfo="skip",
                             name="range of all clubs (SoT share)"))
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


def _pair(a, b, fmt="{:.0f}"):
    """'12–8' per row; '–' where the source has no value."""
    return [f"{fmt.format(x)}–{fmt.format(y)}" if pd.notna(x) and pd.notna(y) else "–" for x, y in zip(a, b)]


def match_log(tr, team, season):
    m = tr[(tr["team"] == team) & (tr["season"] == season)].sort_values("date")
    xg = (_pair(m["xg_for"], m["xg_against"], "{:.2f}") if "xg_for" in m else ["–"] * len(m))
    return pd.DataFrame({
        "Date": m["date"], "Opponent": m["opponent"], "Venue": m["venue"],
        "Score": _pair(m["goals_for"], m["goals_against"]), "Pts": m["points"].astype(int),
        "Shots": _pair(m["shots_for"], m["shots_against"]),
        "On target": _pair(m["shots_on_target_for"], m["shots_on_target_against"]),
        "xG (site)": xg, "Market win %": (m["market_p_win"] * 100).round(0)})


def render(ctx):
    title, q = "Club seasons", "How has a club changed since 2015/16 — and which of its numbers can you trust?"
    st_all, res_all = da.match_outcome(DIR + "season_table.csv"), da.match_outcome(DIR + "club_seasons.json")
    if st_all is not None and "league" not in st_all:          # artifact built before the other leagues
        st_all = st_all.assign(league="epl", curtailed=False)
    if st_all is None or res_all is None:
        ui.page_header(title, q)
        st.info("Build the inputs first (football-data.co.uk, kept local): `python -m src.data.football_data_uk`, then "
                "`python -m src.models.match_outcome.club_seasons`.", icon=":material/build:")
        return
    by_league = res_all.get("leagues") or {"epl": {"name": "Premier League", **res_all}}
    keys = [k for k in LEAGUE_NAMES if k in by_league]
    seasons_all = res_all["seasons"]
    ui.page_header(title, q, context=["football-data.co.uk results · local use only",
                                      f"<b>{len(keys)}</b> league{'s' if len(keys) > 1 else ''}, "
                                      f"{len(seasons_all)} seasons, {seasons_all[0]} → {seasons_all[-1]}",
                                      f"results through {res_all['latest_match_date']}"], tag_keys=("fd", "stat"))
    ui.plain(ctx, "Every match of the big five leagues since 2015/16: results, shots, shots on target and the "
                  "bookmakers' pre-match odds. For any club you see each season's points, how much of the shooting it "
                  "did, how well it finished and saved, and whether it beat what the market expected. Under More, two charts "
                  "test which numbers are skill (they repeat) and which are mostly luck.")
    focus = ctx.get("team")
    home = next((k for k in keys if focus in set(st_all[st_all["league"] == k]["team"])), "epl")
    with ui.toolbar("seasons"):
        league = ui.sticky_choice("cs_league", keys, home)          # first visit: the focus team's league
        st.pills("League", keys, format_func=LEAGUE_NAMES.get, key="cs_league")
        c1, c2 = st.columns([1.1, 2])
        st_tab = st_all[st_all["league"] == league]
        teams = sorted(st_tab["team"].unique())
        latest = st_tab[st_tab["season"] == st_tab["season"].max()]
        leader = latest.loc[latest["pos"].idxmin(), "team"]          # this season's leader as a sensible default
        default = focus if focus in teams else leader
        if st.session_state.get(f"cs_team_{league}") not in teams:  # set here, not via index=, so a jump from Home
            st.session_state[f"cs_team_{league}"] = default         # (which presets the key) raises no warning
        team = c1.selectbox("Club", teams, key=f"cs_team_{league}",
                            help=f"Every club that played a {LEAGUE_NAMES[league]} season since 2015/16. Names as "
                                 "published by football-data.co.uk (abbreviations spelled out).")
        if not ui.is_fan():
            c2.markdown('<p class="ss-side-label">Match-level data only</p>Results, shots, shots on target, odds. No '
                        'players, passes or locations; xG only for the current season, from an unnamed provider.',
                        unsafe_allow_html=True)
    res = by_league[league]
    tr = da.team_results(league)
    seasons, cur_season = res["seasons"], res["current_season"]
    lname = LEAGUE_NAMES[league]
    me = st_tab[st_tab["team"] == team].sort_values("season").reset_index(drop=True)
    full = me[me["complete"]]
    rep, pred = res["repeatability"], res["predict_second_half_ppg"]
    pooled = res_all.get("pooled")

    fan = ui.is_fan()
    items = []
    now = me[me["season"] == cur_season]
    if len(now):
        n = now.iloc[0]
        items.append((f"{cur_season} so far", f"{ui.ordinal(n['pos'])} · {n['Pts']} pts from {n['P']}",
                      f"{n['ppg']:.2f} points per game" if fan or pd.isna(n["xg_for_pm"]) else
                      f"{n['ppg']:.2f} per game; xG {n['xg_for_pm']:.2f}–{n['xg_against_pm']:.2f} per match (site's "
                      "figure)"))
    if len(full):
        nf = len(full)
        sn = "season" if nf == 1 else "seasons"
        b = full.loc[full["ppg"].idxmax()]          # per game: season lengths differ (Ligue 1 went to 18 clubs)
        items.append((f"Best of {nf} full {sn}", f"{b['season']} · {b['Pts']} pts",
                      f"{ui.ordinal(b['pos'])} place, {b['ppg']:.2f} per game; top four in "
                      f"{int((full['pos'] <= 4).sum())} of {nf} {sn}"))
        s0, s1 = me.iloc[0], me.iloc[-1]
        span = (f"{s0['sotr'] * 100:.0f} % → {s1['sotr'] * 100:.0f} %" if len(me) > 1 else f"{s0['sotr'] * 100:.0f} %")
        tot = full["pts_minus_market"].sum()
        if fan:
            items.append(("Versus the bookmakers", f"{tot:+.0f} points",
                          f"over {nf} {sn}: more points than the betting odds expected in "
                          f"{int((full['pts_minus_market'] > 0).sum())} of {nf}" if tot >= 0 else
                          f"over {nf} {sn}: fewer points than the betting odds expected in "
                          f"{int((full['pts_minus_market'] < 0).sum())} of {nf}"))
            items.append(("Share of the shots on target", f"{s1['sotr'] * 100:.0f} %",
                          (f"of those in its matches in {s1['season']} ({s0['sotr'] * 100:.0f} % in {s0['season']}). "
                           if len(me) > 1 else f"of those in its matches in {s1['season']}. ") +
                          "It repeats from one half of a season to the next, so it says more about the team than "
                          "luck does"))
    if fan:
        _fan_body(ctx, items, me, full, st_tab, team, lname, league, res, res_all, pooled, tr, cur_season, now)
        return
    if len(full):
        items.append(("Shots-on-target share", span,
                      (f"{s0['season']} → {s1['season']}; " if len(me) > 1 else f"{s0['season']}; ") +
                      f"repeats within a season (r {rep['sotr']['r']:.2f}), so it measures the team, not luck"))
        items.append(("Versus the bookmakers", f"{tot:+.0f} pts over {nf} {sn}",
                      f"above the market's pre-match expectation in {int((full['pts_minus_market'] > 0).sum())} of "
                      f"{nf} {sn}"))
    items.append(("What predicts the run-in", f"SoT share r {pred['sotr']['r']:.2f} vs points {pred['ppg']['r']:.2f}",
                  f"all {lname} clubs, first half of the season → second half: gap {pred['sotr']['minus_ppg_r']:+.3f} "
                  f"[{pred['sotr']['minus_ppg_ci95'][0]:+.3f}, {pred['sotr']['minus_ppg_ci95'][1]:+.3f}]"))
    ui.takeaways(items)
    a, b = st.columns(2)
    with a:
        _season_panel(team, me, full)
    with b:
        _share_panel(me, st_tab, lname)
    c, d = st.columns(2)
    with c:
        _fa_panel(me)
    with d:
        _pdo_panel(me, rep, lname)
    _tests(league, lname, res, res_all, pooled)
    _tables(team, me, tr, cur_season, now, league)
    _limits()


def _fan_body(ctx, items, me, full, st_tab, team, lname, league, res, res_all, pooled, tr, cur_season, now):
    """Fans: four plain findings and the season-by-season chart; everything else one click away."""
    ui.takeaways(items)
    _season_panel(team, me, full)
    box = ui.more("More: shots, goals, finishing luck and which numbers to trust", "cs_more")
    if box is not None:
        with box:
            a, b = st.columns(2)
            with a:
                _share_panel(me, st_tab, lname)
            with b:
                _fa_panel(me)
            _pdo_panel(me, res["repeatability"], lname)
            _tests(league, lname, res, res_all, pooled)
            _tables(team, me, tr, cur_season, now, league)
    _limits()


def _season_panel(team, me, full):
    best = full.loc[full["ppg"].idxmax()] if len(full) else me.iloc[-1]
    with ui.panel(f"{ui.esc(team)}: points per game by season, best {best['season']} ({best['ppg']:.2f})",
                  "Bars = points per game, label = final position (the season in progress: position now, "
                  "lighter bar). Orange diamonds = the market's expectation: 3 × P(win) + P(draw) from the "
                  "average pre-match odds, per game." +
                  (" † = season stopped early (COVID-19), ranked on points per game as the league did."
                   if me["curtailed"].any() else ""), key="cs_season"):
        st.plotly_chart(season_chart(me), key="cs_season_fig")


def _share_panel(me, st_tab, lname):
    with ui.panel(f"Share of the shots on target: {me.iloc[0]['sotr'] * 100:.0f} % in {me.iloc[0]['season']}, "
                  f"{me.iloc[-1]['sotr'] * 100:.0f} % in {me.iloc[-1]['season']}",
                  "Share of all shots (dotted) and of shots on target (solid) in the club's matches; grey band = "
                  f"range of the {lname} clubs that season; 50 % = even.", key="cs_share"):
        st.plotly_chart(share_chart(me, st_tab), key="cs_share_fig")


def _fa_panel(me):
    with ui.panel(f"Conceding: {me.iloc[0]['GA_pm']:.2f} goals per match in {me.iloc[0]['season']}, "
                  f"{me.iloc[-1]['GA_pm']:.2f} in {me.iloc[-1]['season']}",
                  "Goals (solid) and shots on target (dotted), scored in blue and conceded in orange, per match.",
                  key="cs_fa"):
        st.plotly_chart(for_against_chart(me), key="cs_fa_fig")


def _pdo_panel(me, rep, lname):
    with ui.panel("Finishing and goalkeeping (PDO): the noisy part",
                  f"PDO = goals per shot on target + share of shots on target faced that were kept out, × 100 "
                  f"(league average 100). Across all {lname} clubs it barely repeats from one half of a season to the "
                  f"next (r {rep['pdo']['r']:.2f}), so a high PDO is weak evidence of skill. Hover for both parts.",
                  key="cs_pdo"):
        st.plotly_chart(pdo_chart(me), key="cs_pdo_fig")


def _tests(league, lname, res, res_all, pooled):
    scope_opts = [league] + (["pooled"] if pooled else [])
    scope = st.segmented_control(
        "Skill-or-luck tests on", scope_opts, default=league, key="cs_scope",
        format_func=lambda k: (f"all five leagues ({pooled['n_club_seasons_in_halves_test']:,} club-seasons)"
                               if k == "pooled" else f"{lname} only ({res['n_club_seasons_in_halves_test']} "
                                                     "club-seasons)")) or league
    test = pooled if scope == "pooled" else res
    sample = "all five leagues" if scope == "pooled" else lname
    pred = test["predict_second_half_ppg"]
    e, f = st.columns(2)
    with e:
        with ui.panel("Which numbers repeat? Shot shares yes, finishing and saves hardly",
                      f"{sample}, all {test['n_club_seasons_in_halves_test']:,} complete club-seasons: each number "
                      "in a club's first half of the season vs its second half (19 + 19 games with 20 clubs, 17 + 17 "
                      "with 18). Orange = finishing / goalkeeping proxies. 95 % CIs from "
                      f"{res_all['n_boot']:,} bootstrap resamples of club-seasons.", key="cs_rep"):
            st.plotly_chart(checks_chart(test, "rep"), key="cs_rep_fig")
    with f:
        sig = [k for k, v in pred.items() if k != "ppg" and v["minus_ppg_ci95"][0] > 0]
        names = " and ".join(pred[k]["label"] for k in sig) if sig else "nothing"
        with ui.panel(f"Predicting the second half: {names} beat{'s' if len(sig) == 1 else ''} the points table",
                      "First-half numbers vs second-half points per game; dotted line = first-half points. A gap "
                      "counts only if its paired 95 % CI excludes 0: " + ", ".join(
                          f"{pred[k]['label']} {pred[k]['minus_ppg_r']:+.3f} [{pred[k]['minus_ppg_ci95'][0]:+.3f}, "
                          f"{pred[k]['minus_ppg_ci95'][1]:+.3f}]" for k in pred if k != "ppg") + ".", key="cs_pred"):
            st.plotly_chart(checks_chart(test, "pred"), key="cs_pred_fig")


def _tables(team, me, tr, cur_season, now, league):
    if tr is not None and cur_season and len(now):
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
                           file_name=f"squadsync_seasons_{league}_{team.replace(' ', '_')}.csv", mime="text/csv",
                           icon=":material/download:", key="cs_dl")


def _limits():
    ui.limitation("football-data.co.uk, match level: results, shots, shots on target, corners, cards and average "
                  "pre-match odds. No players, passes or locations, so nothing here is about tactics or individuals. "
                  "Positions: points, then goal difference, then goals (the leagues' real tie-breakers differ, e.g. "
                  "head-to-head in La Liga and Serie A, so a tied position can differ from the official table). "
                  "Points come from results only: deductions imposed by a league (for example Everton and "
                  "Nottingham Forest in 2023/24, Juventus in 2022/23) are not applied. "
                  "Ligue 1 2019/20 was stopped after 27–28 games and is ranked on points per game, as the league "
                  "did; it is left out of the tests. The save rate also absorbs blocks and own "
                  "goals. The current season's xG comes from the site, provider not stated; it is not comparable "
                  "with StatsBomb xG. The source is 'All Rights Reserved': data and derived tables stay on this "
                  "computer and are not committed.")
