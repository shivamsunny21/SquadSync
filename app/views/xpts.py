"""Expected points: which teams of 2015/16 got more (or fewer) points than their chances deserved, and does
xG predict the rest of a season better than the table does?"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.data.multi_league import LEAGUE_NAMES
from src.viz.pitch import BLUE, GRID, INK, INK2, MUTED, ORANGE, SEQ, rgba, style_figure

KEY = {v: k for k, v in LEAGUE_NAMES.items()}


def table(pm, league_key):
    t = pm[pm["league_key"] == league_key].groupby("team").agg(
        P=("points", "size"), Pts=("points", "sum"), xPts=("xpts", "sum"), GF=("gf", "sum"), GA=("ga", "sum"),
        xGF=("xg_for", "sum"), xGA=("xg_against", "sum"))
    t["Pts − xPts"] = t["Pts"] - t["xPts"]
    t["GD"] = t["GF"] - t["GA"]
    t = t.sort_values(["Pts", "GD", "GF"], ascending=False)
    t["Pos"] = np.arange(1, len(t) + 1)
    t["xPos"] = t["xPts"].rank(ascending=False, method="min").astype(int)
    return t.reset_index()


def dumbbell(t, focus):
    t = t.iloc[::-1]
    fig = go.Figure()
    for r in t.itertuples():
        fig.add_trace(go.Scatter(x=[r.xPts, r.Pts], y=[r.team, r.team], mode="lines", showlegend=False,
                                 line=dict(color=rgba(INK2, 0.45), width=2), hoverinfo="skip"))
    cd = np.stack([t["Pts"], t["xPts"], t["Pts − xPts"], t["Pos"], t["xPos"]], axis=1)
    hover = ("<b>%{y}</b><br>points %{customdata[0]} (" + "%{customdata[3]}" + ". place)<br>expected %{customdata[1]:.1f}"
             " (%{customdata[4]}. on xPts)<br>difference %{customdata[2]:+.1f}<extra></extra>")
    fig.add_trace(go.Scatter(x=t["xPts"], y=t["team"], mode="markers", name="expected points (xPts)",
                             marker=dict(size=10, color="rgba(0,0,0,0)", line=dict(color=ORANGE, width=2.2)),
                             customdata=cd, hovertemplate=hover))
    fig.add_trace(go.Scatter(x=t["Pts"], y=t["team"], mode="markers", name="actual points",
                             marker=dict(size=10, color=BLUE, line=dict(color="#0e1117", width=1)),
                             customdata=cd, hovertemplate=hover))
    fig.update_yaxes(tickfont=dict(size=11), ticktext=[f"<b>{x}</b>" if x == focus else x for x in t["team"]],
                     tickvals=list(t["team"]))
    fig.update_layout(xaxis_title="points over the season", margin_l=10)
    return style_figure(fig, max(420, 24 * len(t) + 80))


def race(pm, teams):
    fig = go.Figure()
    for team, color in zip(teams, [BLUE, ORANGE]):
        d = pm[pm["team"] == team].sort_values("match_date")
        n = np.arange(1, len(d) + 1)
        fig.add_trace(go.Scatter(x=n, y=d["points"].cumsum(), mode="lines", name=f"{team}: points",
                                 line=dict(color=color, width=2.4),
                                 customdata=np.stack([d["match_date"], d["opponent"], d["gf"], d["ga"]], axis=1),
                                 hovertemplate="match %{x} · %{customdata[0]} vs %{customdata[1]} %{customdata[2]}–"
                                               "%{customdata[3]}<br>points %{y}<extra></extra>"))
        fig.add_trace(go.Scatter(x=n, y=d["xpts"].cumsum(), mode="lines", name=f"{team}: expected",
                                 line=dict(color=color, width=2, dash="dot"),
                                 hovertemplate="match %{x}<br>expected %{y:.1f}<extra></extra>"))
    fig.update_layout(xaxis_title="matches played", yaxis_title="cumulative points")
    return style_figure(fig, 400)


def predictive_chart(pt):
    keys = ["points", "goal_diff", "xg_diff", "xpts"]
    p = pt["predictors"]
    fig = go.Figure(go.Scatter(
        x=[p[k]["r"] for k in keys], y=[p[k]["label"] for k in keys], mode="markers",
        marker=dict(size=12, color=[MUTED if k in ("points", "goal_diff") else BLUE for k in keys]),
        error_x=dict(type="data", symmetric=False, color=INK2, thickness=1.5, width=0,
                     array=[p[k]["r_ci95"][1] - p[k]["r"] for k in keys],
                     arrayminus=[p[k]["r"] - p[k]["r_ci95"][0] for k in keys]),
        hovertemplate="%{y}: r = %{x:.3f}<extra></extra>"))
    fig.add_vline(p["points"]["r"], line=dict(color=GRID, dash="dot"))
    fig.update_layout(xaxis=dict(title="correlation with second-half points per match (r, 95 % CI)", range=[0.3, 0.9]),
                      yaxis=dict(title="first half of the season"))
    return style_figure(fig, 300)


def replay_heatmap(pos, tt, team):
    """Teams (rows, actual table order) x final position (columns): share of the replays."""
    order = tt.sort_values("actual_pos")["team"].tolist()
    n = len(order)
    z = pos.pivot(index="team", columns="position", values="prob").reindex(order)
    zt = z.to_numpy() * 100
    text = np.where(zt >= 9.5, np.char.mod("%.0f", zt), "")
    ylab = [f"<b>{ui.esc(t)}</b>" if t == team else ui.esc(t) for t in order]
    fig = go.Figure(go.Heatmap(
        z=zt, x=list(range(1, n + 1)), y=ylab, colorscale=SEQ, zmin=0, zmax=max(60.0, float(zt.max())),
        xgap=2, ygap=2, text=text, texttemplate="%{text}", textfont=dict(size=10, color=INK),
        colorbar=dict(title=dict(text="% of replays", font=dict(color=INK2, size=11)), thickness=10, outlinewidth=0,
                      tickfont=dict(color=INK2, size=10)),
        hovertemplate="%{y}: finished %{x} in %{z:.1f} % of replays<extra></extra>"))
    act = tt.set_index("team").loc[order, "actual_pos"].to_numpy()
    fig.add_trace(go.Scatter(x=act, y=ylab, mode="markers", name="actual finish", hoverinfo="skip",
                             marker=dict(symbol="square-open", size=17, color=ORANGE, line=dict(width=2.5))))
    fig.update_layout(xaxis=dict(title="final position in the replayed season", dtick=1, side="top", showgrid=False,
                                 range=[0.5, n + 0.5]),
                      yaxis=dict(autorange="reversed", showgrid=False),
                      legend=dict(orientation="h", y=-0.04, x=1, xanchor="right"))
    return style_figure(fig, 34 + 24 * n + 80)


def replay_section(league, lk, team):
    pos, tt, j = cl.season_sim()
    if pos is None:
        return
    pos, tt = pos[pos["league_key"] == lk], tt[tt["league_key"] == lk]
    lj = j["leagues"][lk]
    champ = tt.set_index("team").loc[lj["champion"]]
    me = tt.set_index("team").loc[team]
    with ui.panel(f"Replaying the {league} {j['n_sim']:,} times from its chances: {ui.esc(lj['champion'])} "
                  f"win the title in {champ['p_title'] * 100:.1f} %"
                  + ("" if lj["most_likely_champion"] == lj["champion"] else
                     f", {ui.esc(lj['most_likely_champion'])} in {lj['its_p_title'] * 100:.0f} %"),
                  "Every match replayed with each shot scoring at the rate of its xG; cells = share of replays in "
                  "which the team (row) finished in that position (numbers shown from 10 %). Orange square = where "
                  "they actually finished. Ties: points, goal difference, goals scored. A description of the chances, "
                  "not a forecast.", key="xp_sim"):
        st.plotly_chart(replay_heatmap(pos, tt, team), key="xp_sim_fig")
        st.caption(f"{team}: {me['actual_points']} points; in the replays {me['sim_mean']:.1f} on average "
                   f"(90 % of replays between {me['sim_p05']:.0f} and {me['sim_p95']:.0f}); at least "
                   f"{me['actual_points']} points in {me['p_at_least_actual'] * 100:.1f} % of replays. Title "
                   f"{me['p_title'] * 100:.1f} % · top four {me['p_top4'] * 100:.0f} % · bottom three "
                   f"{me['p_bottom3'] * 100:.1f} %.")


def render(ctx):
    title, q = "Expected points", "Who got more points than their chances deserved?"
    ep, pm = cl.expected_points(), cl.expected_points_table()
    if ep is None or pm is None:
        ui.page_header(title, q)
        st.info("Run `python -m src.models.value.expected_points` (after `python -m src.features.match_timeline`).",
                icon=":material/build:")
        return
    ui.page_header(title, q, context=[cl.CONTEXT, f"<b>{ep['matches']:,}</b> matches · xPts from shot xG"],
                   tag_keys=("sb", "stat"))
    ui.plain(ctx, "Every shot has a chance of going in (its xG). Adding those chances up for both teams tells us how "
                  "often each side would win a match like this one. Over a season that gives 'expected points'. A team "
                  "far above its expected points was clinical, had a great goalkeeper — or was lucky.")
    ts = cl.team_style()
    focus = ctx.get("team")
    default_lg = ts.set_index("team")["league"].get(focus, "Premier League")
    with ui.toolbar("xpts"):
        c1, c2 = st.columns([1.6, 1.2])
        league = c1.segmented_control("League", cl.LEAGUES, default=default_lg, key="xp_league") or default_lg
        lk = KEY[league]
        t = table(pm, lk)
        teams = t["team"].tolist()
        team = c2.selectbox("Highlight team", teams, index=teams.index(focus) if focus in teams else 0,
                            key=f"xp_team_{lk}")
    lucky = pm.groupby(["league_key", "team"]).agg(d=("points", "sum"), x=("xpts", "sum"))
    lucky["diff"] = lucky["d"] - lucky["x"]
    lu, un = lucky["diff"].idxmax(), lucky["diff"].idxmin()
    champ, xchamp = t.iloc[0], t.sort_values("xPts", ascending=False).iloc[0]
    me = t[t["team"] == team].iloc[0]
    pt = ep["predictive_test"]["predictors"]
    fan = ui.is_fan()
    if fan:
        ui.takeaways([
            (f"{league} champion", f"{ui.esc(champ['team'])} · {champ['Pts']} pts",
             f"their chances were worth {champ['xPts']:.0f}; the best chances belonged to {ui.esc(xchamp['team'])}"),
            ("Luckiest (or most clinical)", f"{ui.esc(lu[1])} {lucky.loc[lu, 'diff']:+.0f} pts",
             f"more points than their chances deserved, all four leagues ({cl.LEAGUE_SHORT[LEAGUE_NAMES[lu[0]]]})"),
            ("Unluckiest", f"{ui.esc(un[1])} {lucky.loc[un, 'diff']:+.0f} pts",
             f"fewer points than their chances deserved ({cl.LEAGUE_SHORT[LEAGUE_NAMES[un[0]]]}); a typical team is "
             f"{ep['mean_abs_points_minus_xpts']:.0f} points off"),
            (f"{team}", f"{me['Pts']} pts · chances worth {me['xPts']:.0f}",
             f"{ui.ordinal(me['Pos'])} in the table, {ui.ordinal(me['xPos'])} on chances"),
        ])
    else:
        ui.takeaways([
            (f"{league} champion", f"{ui.esc(champ['team'])} · {champ['Pts']} pts",
             f"expected {champ['xPts']:.1f} ({champ['Pts − xPts']:+.1f}); top on xPts: {ui.esc(xchamp['team'])} "
             f"({xchamp['xPts']:.1f})"),
            ("Most above expectation", f"{ui.esc(lu[1])} {lucky.loc[lu, 'diff']:+.1f}",
             f"points vs xPts, all four leagues ({cl.LEAGUE_SHORT[LEAGUE_NAMES[lu[0]]]})"),
            ("Most below expectation", f"{ui.esc(un[1])} {lucky.loc[un, 'diff']:+.1f}",
             f"({cl.LEAGUE_SHORT[LEAGUE_NAMES[un[0]]]}); typical gap {ep['mean_abs_points_minus_xpts']:.1f} points"),
            (f"{team}", f"{me['Pts']} pts · {me['xPts']:.1f} expected",
             f"{ui.ordinal(me['Pos'])} in the table, {ui.ordinal(me['xPos'])} on xPts"),
            ("Predicting the run-in", f"r {pt['xg_diff']['r']:.2f} vs {pt['points']['r']:.2f}",
             f"first-half xG difference vs points; gap {pt['xg_diff']['minus_points_r']:+.2f} "
             f"[{pt['xg_diff']['minus_points_ci95'][0]:+.2f}, {pt['xg_diff']['minus_points_ci95'][1]:+.2f}] — "
             "suggestive, not established"),
        ])
    def predictive_panel():
        with ui.panel("xG predicts the second half a little better than the table — not significantly",
                      f"{ep['predictive_test']['n_teams']} teams: their first-half numbers vs their points per match in "
                      "the second half. 95 % CIs from 2,000 bootstrap resamples of teams; the paired gap to points "
                      f"is {pt['xg_diff']['minus_points_r']:+.3f} [{pt['xg_diff']['minus_points_ci95'][0]:+.3f}, "
                      f"{pt['xg_diff']['minus_points_ci95'][1]:+.3f}] for xG difference and "
                      f"{pt['xpts']['minus_points_r']:+.3f} [{pt['xpts']['minus_points_ci95'][0]:+.3f}, "
                      f"{pt['xpts']['minus_points_ci95'][1]:+.3f}] for xPts.", key="xp_pred"):
            st.plotly_chart(predictive_chart(ep["predictive_test"]), key="xp_pred_fig")

    def season_table():
        with ui.details(f"{league} table with expected points"):
            view = t[["Pos", "team", "P", "Pts", "xPts", "Pts − xPts", "xPos", "GF", "GA", "xGF", "xGA"]].rename(
                columns={"team": "Team"})
            st.dataframe(view, hide_index=True, column_config={
                "xPts": st.column_config.NumberColumn(format="%.1f"),
                "Pts − xPts": st.column_config.NumberColumn(format="%+.1f"),
                "xGF": st.column_config.NumberColumn(format="%.1f"),
                "xGA": st.column_config.NumberColumn(format="%.1f")})
            st.download_button("Download table (CSV)", view.round(3).to_csv(index=False).encode("utf-8"),
                               file_name=f"squadsync_xpts_{lk}.csv", mime="text/csv", icon=":material/download:",
                               key="xp_dl")

    a, b = st.columns([1.05, 1])
    with a:
        top = t.loc[t["Pts − xPts"].abs().idxmax()]
        with ui.panel(f"Biggest gap in the {league}: {ui.esc(top['team'])} {top['Pts − xPts']:+.1f} points",
                      "Blue = points won; orange ring = the points their chances were worth (the quality of every shot "
                      "in their matches). Sorted by the table." if fan else
                      "Blue = points won, orange ring = expected points from the xG of every shot in their matches. "
                      "Sorted by the actual table.", key="xp_dumb"):
            st.plotly_chart(dumbbell(t, team), key="xp_dumb_fig")
    with b:
        rivals = [team] + ([champ["team"]] if champ["team"] != team else [t.iloc[1]["team"]])
        with ui.panel(f"{ui.esc(rivals[0])} vs {ui.esc(rivals[1])}: points and expected points, match by match",
                      "Solid = points, dotted = expected points (cumulative). When the solid line runs above the "
                      "dotted one, the team is collecting more than its chances suggest.", key="xp_race"):
            st.plotly_chart(race(pm[pm["league_key"] == lk], rivals), key="xp_race_fig")
        if not fan:
            predictive_panel()
    if fan:
        box = ui.more("More: replay the season 10,000 times, the full table, and does xG predict the run-in?",
                      "xp_more")
        if box is not None:
            with box:
                replay_section(league, lk, team)
                predictive_panel()
                season_table()
    else:
        replay_section(league, lk, team)
        season_table()
    ui.limitation(f"Expected points treat every shot as an independent chance with probability = StatsBomb xG "
                  "(penalties included); rebounds make shots within one attack dependent, and own goals are not "
                  f"shots. Within a match this describes, it does not forecast (RPS {ep['same_match_rps']:.3f} vs "
                  f"{ep['same_match_rps_base_rate']:.3f} for base rates, using the match's own xG). Points above xPts "
                  "mix finishing, goalkeeping, game management and luck — the data cannot separate them. 2015/16 "
                  "only; Ligue 1 lacks 3 fixtures.")
