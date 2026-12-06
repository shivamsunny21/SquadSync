"""Premier League current season: table, Dixon-Coles ratings, simulation, matchups and model evaluation.

Uses football-data.co.uk results (local only) and artifacts/match_outcome/ from
python -m src.models.match_outcome.dixon_coles. Independent of the event dataset.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.models.match_outcome.dixon_coles import expected_goals, outcome_probs, score_matrix
from src.viz.pitch import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, SEQ, SURFACE, style_figure

AXIS_COLOR = "#6b7584"
MODEL_NAME = {"dixon_coles": "Dixon-Coles", "independent_poisson": "Independent Poisson (ρ = 0)",
              "base_rate": "Base rate (H/D/A frequencies)", "market_average_odds": "Bookmaker market (average odds)"}
MODEL_COLOR = {"dixon_coles": BLUE, "market_average_odds": ORANGE, "independent_poisson": AQUA, "base_rate": INK2}
MODEL_SYMBOL = {"dixon_coles": "circle", "market_average_odds": "diamond", "independent_poisson": "square",
                "base_rate": "x"}


def _form(results, season):
    s = results[results["season"] == season].sort_values("date")
    rows = []
    for side, other in (("home", "away"), ("away", "home")):
        g = s.assign(team=s[f"{side}_team"], gf=s[f"{side}_goals"], ga=s[f"{other}_goals"])
        rows.append(g[["date", "team", "gf", "ga"]])
    t = pd.concat(rows).sort_values("date")
    t["r"] = np.select([t["gf"] > t["ga"], t["gf"] == t["ga"]], ["W", "D"], "L")
    return t.groupby("team")["r"].apply(lambda r: " ".join(r.tail(5))).to_dict()


def render(ctx):
    met, params = da.match_outcome("metrics.json"), da.match_outcome("params.json")
    results = da.results()
    if met is None or params is None or results is None:
        ui.header("Premier League — current season", "Build the inputs first: python -m src.data.football_data_uk, "
                                                   "then python -m src.models.match_outcome.dixon_coles")
        return
    season = met["current"]["season"]
    cur = met["current"]
    ui.header(f"Premier League {season}",
              f"Results through {params['fitted_through']} · {cur['played']} of {cur['played'] + cur['remaining_fixtures']} "
              "matches played. Team strength from a Dixon-Coles model refitted on every result so far.",
              eyebrow="football-data.co.uk match results · local use only")
    ui.tags("stat", "fd")
    ui.plain(ctx, "This page uses only real results: goals scored and conceded by every team, weighted towards recent "
                  "matches. From those it estimates each team's attack and defence strength, then plays the rest of "
                  "the season thousands of times to see how often each team finishes where.")

    table, sim = da.match_outcome("current_table.csv"), da.match_outcome("season_simulation.csv")
    ratings, pos = da.match_outcome("current_ratings.csv"), da.match_outcome("position_distribution.csv")
    teams = sorted(table["team"])
    focus = st.selectbox("Highlight team", teams, index=teams.index("Arsenal") if "Arsenal" in teams else 0,
                         key="lg_focus")
    sub = st.tabs(["Table & projection", "Team strength", "Matchup explorer", "Model evaluation"])
    with sub[0]:
        table_tab(table, sim, pos, results, season, focus, cur)
    with sub[1]:
        strength_tab(ratings, results, season, focus, params)
    with sub[2]:
        matchup_tab(params, results, season, teams, focus)
    with sub[3]:
        evaluation_tab(met)


def table_tab(table, sim, pos, results, season, focus, cur):
    form = _form(results, season)
    t = table.merge(sim[["team", "expected_points", "points_p10", "points_p90", "p_title", "p_top4", "p_relegation"]],
                    on="team")
    t.insert(0, "Pos", range(1, len(t) + 1))
    t["Form (last 5)"] = t["team"].map(form)
    k = st.columns(4)
    me = t[t["team"] == focus].iloc[0]
    k[0].metric(f"{focus} · position", f"{int(me['Pos'])}", help=f"{int(me['points'])} points from {int(me['played'])} matches")
    k[1].metric("Projected points", f"{me['expected_points']:.0f}",
                help=f"80 % of simulations between {me['points_p10']:.0f} and {me['points_p90']:.0f}")
    k[2].metric("Title probability", f"{me['p_title']:.0%}")
    k[3].metric("Top-4 probability", f"{me['p_top4']:.0%}")

    st.markdown("#### League table and projection")
    view = t[["Pos", "team", "played", "won", "drawn", "lost", "goal_diff", "points",
              "Form (last 5)", "expected_points", "p_title", "p_top4", "p_relegation"]].rename(columns={
        "team": "Team", "played": "P", "won": "W", "drawn": "D", "lost": "L", "goals_for": "GF", "goals_against": "GA",
        "goal_diff": "GD", "points": "Pts", "expected_points": "Proj. pts", "p_title": "Title", "p_top4": "Top 4",
        "p_relegation": "Relegation"})
    px = {"Pos": 44, "P": 40, "W": 40, "D": 40, "L": 40, "GD": 48, "Pts": 48}
    st.dataframe(view, hide_index=True, height=738, column_config={
        **{c: st.column_config.NumberColumn(width=w) for c, w in px.items()},
        "Team": st.column_config.TextColumn(width=190),
        "Form (last 5)": st.column_config.TextColumn(width=110),
        "Proj. pts": st.column_config.NumberColumn(format="%.0f", width=72),
        "Title": st.column_config.NumberColumn(format="percent", width=80),
        "Top 4": st.column_config.NumberColumn(format="percent", width=80),
        "Relegation": st.column_config.NumberColumn(format="percent", width=90)})

    l, r = st.columns([1, 1.35])
    with l:
        st.markdown("#### Projected final points")
        s = sim.sort_values("expected_points")
        colors = [BLUE if x == focus else MUTED for x in s["team"]]
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=s["expected_points"], y=s["team"], mode="markers",
            marker=dict(size=10, color=colors, line=dict(color=SURFACE, width=2)),
            error_x=dict(type="data", symmetric=False, array=s["points_p90"] - s["expected_points"],
                         arrayminus=s["expected_points"] - s["points_p10"], color=AXIS_COLOR, thickness=1.5, width=0),
            customdata=s[["current_points", "points_p10", "points_p90"]].to_numpy(),
            hovertemplate="<b>%{y}</b><br>now %{customdata[0]} pts<br>projected %{x:.1f} "
                          "(80%: %{customdata[1]:.0f}–%{customdata[2]:.0f})<extra></extra>"))
        fig.update_layout(xaxis_title="final points (10th–90th percentile)", showlegend=False)
        st.plotly_chart(style_figure(fig, 600))
    with r:
        st.markdown("#### Where each team finishes (share of simulations)")
        order = sim.sort_values("expected_points", ascending=False)["team"].tolist()
        z = pos.set_index(pos.columns[0]).loc[order]
        fig = go.Figure(go.Heatmap(
            z=z.to_numpy(), x=[str(c) for c in z.columns], y=order, colorscale=SEQ, zmin=0,
            zmax=float(z.to_numpy().max()), xgap=2, ygap=2,
            colorbar=dict(title="share", tickformat=".0%", tickfont=dict(color=INK2)),
            hovertemplate="%{y}<br>finishes %{x}: %{z:.1%}<extra></extra>"))
        fig.update_layout(xaxis_title="final position", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_figure(fig, 600))
    ui.limitation(f"{cur['simulation_note'].capitalize()}. {cur['remaining_fixtures']} remaining fixtures; no "
                  "fixture-date, injury or transfer information is used.")



def strength_tab(ratings, results, season, focus, params):
    l, r = st.columns([1.2, 1])
    with l:
        st.markdown("#### Attack vs defence rating")
        fig = go.Figure()
        for promoted, sym in [(False, "circle"), (True, "diamond")]:
            d = ratings[ratings["promoted_this_season"] == promoted]
            fig.add_trace(go.Scatter(
                x=d["attack"], y=d["defence"], mode="markers+text", text=[da.short(t) for t in d["team"]],
                textposition="top center", textfont=dict(size=10, color=[INK if t == focus else INK2 for t in d["team"]]),
                marker=dict(size=[15 if t == focus else 10 for t in d["team"]], symbol=sym,
                            color=[BLUE if t == focus else MUTED for t in d["team"]], line=dict(color=SURFACE, width=2)),
                name="promoted this season" if promoted else "other teams", customdata=d[["team", "net_rating"]].to_numpy(),
                hovertemplate="<b>%{customdata[0]}</b><br>attack %{x:+.2f}<br>defence %{y:+.2f}<br>net %{customdata[1]:+.2f}"
                              "<extra></extra>"))
        fig.add_hline(y=0, line_color=GRID)
        fig.add_vline(x=0, line_color=GRID)
        fig.update_layout(xaxis_title="attack (log scale, 0 = league average)",
                          yaxis_title="defence (higher = concedes less)")
        st.plotly_chart(style_figure(fig, 500))
        st.caption("Ratings are on the log-goal scale: +0.20 attack ≈ 22 % more goals than an average team against the "
                   "same opponent. ◆ = promoted this season (includes the shared promoted-team offset).")
    with r:
        st.markdown("#### Expected goals per match vs an average team")
        t = ratings[["team", "exp_goals_for_vs_avg", "exp_goals_against_vs_avg", "net_rating"]].rename(columns={
            "team": "Team", "exp_goals_for_vs_avg": "Goals for", "exp_goals_against_vs_avg": "Goals against",
            "net_rating": "Net rating"})
        st.dataframe(t, hide_index=True, height=500, column_config={
            c: st.column_config.NumberColumn(format="%.2f") for c in ["Goals for", "Goals against"]} | {
            "Net rating": st.column_config.NumberColumn(format="%+.2f")})
        st.caption(f"Model goals averaged over home and away. Home advantage multiplies the home side's expected goals by {np.exp(params['home']):.2f}; "
                   f"time-decay half-life {params['half_life_days']:.0f} days; ridge λ = {params['ridge']:g}.")

    cur = results[results["season"] == season]
    if cur["home_xg"].notna().any():
        st.markdown("#### Published xG this season")
        rows = []
        for side, other in (("home", "away"), ("away", "home")):
            rows.append(cur.assign(team=cur[f"{side}_team"], xg=cur[f"{side}_xg"], xga=cur[f"{other}_xg"],
                                   gf=cur[f"{side}_goals"], ga=cur[f"{other}_goals"])[["team", "xg", "xga", "gf", "ga"]])
        x = pd.concat(rows).groupby("team").agg(matches=("gf", "size"), xg=("xg", "mean"), xga=("xga", "mean"),
                                                 gf=("gf", "mean"), ga=("ga", "mean")).reset_index()
        x = x.sort_values("xg", ascending=False)
        fig = go.Figure()
        fig.add_trace(go.Bar(x=x["team"], y=x["xg"], name="xG for / match", marker_color=BLUE, marker_line_width=0))
        fig.add_trace(go.Bar(x=x["team"], y=x["xga"], name="xG against / match", marker_color=ORANGE, marker_line_width=0))
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, yaxis_title="xG per match")
        fig.update_xaxes(tickangle=-40)
        st.plotly_chart(style_figure(fig, 380))
        ui.limitation("xG values as published in the football-data.co.uk file; the provider and model are not stated "
                      "there. They are not produced by SquadSync and are not used by the Dixon-Coles model.")


def matchup_tab(params, results, season, teams, focus):
    st.markdown("#### Hypothetical matchup")
    st.caption(f"What the model expects if these teams met now, using ratings as of {params['fitted_through']}. A "
               "rating comparison — not a fixture prediction (no team news, no lineups).")
    c1, c2 = st.columns(2)
    home = c1.selectbox("Home team", teams, index=teams.index(focus), key="mu_home")
    away_opts = [t for t in teams if t != home]
    away = c2.selectbox("Away team", away_opts, key=f"mu_away_{home}")
    promoted = set(params.get("promoted_current_season", []))
    lam, mu = expected_goals(params, [home], [away], [home in promoted], [away in promoted])
    grid = score_matrix(lam, mu, params["rho"])[0]
    p = outcome_probs(grid[None])[0]

    k = st.columns(5)
    k[0].metric(f"{da.short(home)} win", f"{p[0]:.0%}")
    k[1].metric("Draw", f"{p[1]:.0%}")
    k[2].metric(f"{da.short(away)} win", f"{p[2]:.0%}")
    k[3].metric(f"{da.short(home)} goals (mean)", f"{lam[0]:.2f}", help="Model-expected goals for the home team (Poisson mean of the Dixon-Coles rating model, not shot-based xG)")
    k[4].metric(f"{da.short(away)} goals (mean)", f"{mu[0]:.2f}", help="Model-expected goals for the away team (Poisson mean of the Dixon-Coles rating model, not shot-based xG)")

    fig = go.Figure()
    for val, name, color in [(p[0], f"{home} win", BLUE), (p[1], "Draw", MUTED), (p[2], f"{away} win", ORANGE)]:
        fig.add_trace(go.Bar(x=[val], y=[""], orientation="h", name=name, marker_color=color, marker_line_width=0,
                             text=[f"{name} {val:.0%}"], textposition="inside", insidetextanchor="middle",
                             textfont=dict(color="#ffffff"), hovertemplate=f"{name}: {val:.1%}<extra></extra>"))
    fig.update_layout(barmode="stack", xaxis=dict(range=[0, 1], visible=False), yaxis=dict(visible=False),
                      showlegend=False, bargap=0.1)
    st.plotly_chart(style_figure(fig, 110))

    l, r = st.columns([1.2, 1])
    with l:
        n = 7
        g = grid[:n, :n]
        fig = go.Figure(go.Heatmap(z=g, x=[str(i) for i in range(n)], y=[str(i) for i in range(n)], colorscale=SEQ,
                                   xgap=2, ygap=2, colorbar=dict(title="P", tickformat=".0%", tickfont=dict(color=INK2)),
                                   hovertemplate=f"{da.short(home)} %{{y}} – %{{x}} {da.short(away)}: %{{z:.1%}}"
                                                 "<extra></extra>"))
        fig.update_layout(title="Scoreline probabilities", xaxis_title=f"{away} goals", yaxis_title=f"{home} goals",
                          yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_figure(fig, 420))
    with r:
        flat = [(i, j, grid[i, j]) for i in range(grid.shape[0]) for j in range(grid.shape[1])]
        top = sorted(flat, key=lambda t: -t[2])[:6]
        st.markdown("**Most likely scorelines**")
        st.dataframe(pd.DataFrame([{"Score": f"{i}–{j}", "Probability": v} for i, j, v in top]), hide_index=True,
                     column_config={"Probability": st.column_config.ProgressColumn(min_value=0, max_value=float(top[0][2]),
                                                                                    format="percent")})
        played = results[(results["season"] == season) & (results["home_team"] == home) & (results["away_team"] == away)]
        if len(played):
            r0 = played.iloc[0]
            ui.evidence([f"Already played this season on {str(r0['date'])[:10]}: <b>{home} {int(r0['home_goals'])}–"
                         f"{int(r0['away_goals'])} {away}</b>. The model's ratings include that result."])
        else:
            st.caption("This home/away pairing has not been played yet this season.")


def evaluation_tab(met):
    test = met["test"]
    o = test["overall"]
    st.markdown(f"#### Rolling forecast, {', '.join(met['protocol']['test_seasons'])}")
    st.caption(f"{test['n_matches']:,} matches. Before every calendar week the model is refitted on earlier matches "
               f"only ({met['protocol']['window_days']}-day window) and predicts that week. Half-life "
               f"{met['selected']['half_life_days']:.0f} days and ridge {met['selected']['ridge']:g} were chosen on "
               f"validation seasons {', '.join(met['protocol']['validation_seasons'])}. Lower RPS / log loss / Brier "
               "is better.")
    rows = []
    for k, r in o.items():
        ci = r.get("diff_vs_dixon_coles_ci95", {}).get("rps")
        rows.append({"Model": MODEL_NAME[k], "RPS": r["rps"], "Log loss": r["log_loss"], "Brier": r["brier"],
                     "Accuracy": r["accuracy"], "Δ RPS vs Dixon-Coles (95% CI)": ui.fmt_ci(ci, 4) if ci else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        **{c: st.column_config.NumberColumn(format="%.4f") for c in ["RPS", "Log loss", "Brier"]},
        "Accuracy": st.column_config.NumberColumn(format="percent")})

    lines = []
    for k in ("base_rate", "independent_poisson", "market_average_odds"):
        ci = o[k]["diff_vs_dixon_coles_ci95"]["rps"]
        v = ui.verdict(ci, higher_is_better=False)   # verdict for model k relative to Dixon-Coles
        lines.append(f"{MODEL_NAME[k]} vs Dixon-Coles (RPS): {ui.verdict_html(v)} "
                     f"<span style='color:{INK2}'>Δ {ui.fmt_ci(ci, 4)}</span>")
    lines.append(f"Average fitted ρ = {test['mean_rho']:+.3f} and the ρ = 0 ablation is "
                 f"{'indistinguishable' if ui.verdict(o['independent_poisson']['diff_vs_dixon_coles_ci95']['rps']) == 'tied' else 'different'}"
                 ": the low-score correction barely matters for H/D/A probabilities here. Mean home advantage: "
                 f"the home side's expected goals are multiplied by {np.exp(test['mean_home_adv']):.2f}.")
    ui.evidence(lines)

    l, r = st.columns(2)
    with l:
        st.markdown("**RPS by season**")
        fig = go.Figure()
        seasons = list(test["by_season"])
        for k in ("dixon_coles", "independent_poisson", "market_average_odds", "base_rate"):
            fig.add_trace(go.Scatter(x=seasons, y=[test["by_season"][s][k]["rps"] for s in seasons], name=MODEL_NAME[k],
                                     mode="lines+markers", line=dict(color=MODEL_COLOR[k], width=2),
                                     marker=dict(size=9, symbol=MODEL_SYMBOL[k]),
                                     hovertemplate=MODEL_NAME[k] + "<br>%{x}: RPS %{y:.4f}<extra></extra>"))
        fig.update_layout(yaxis_title="mean RPS (lower = better)", legend=dict(orientation="h", y=-0.2, yanchor="top"))
        st.plotly_chart(style_figure(fig, 400, legend_top=False))
        st.caption(f"The last season is partial ({met['current']['played']} matches).")
    with r:
        cal = da.match_outcome("calibration.csv")
        outcome = st.radio("Calibration of", ["H", "D", "A"], horizontal=True, key="lg_cal",
                           format_func={"H": "Home win", "D": "Draw", "A": "Away win"}.get)
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=INK2, width=1), name="perfect",
                        hoverinfo="skip")
        for k in ("dixon_coles", "market_average_odds"):
            c = cal[(cal["model"] == k) & (cal["outcome"] == outcome) & (cal["n"] >= 10)]
            fig.add_scatter(x=c["mean_predicted"], y=c["observed_rate"], mode="lines+markers", name=MODEL_NAME[k],
                            line=dict(color=MODEL_COLOR[k], width=2), marker=dict(size=9, symbol=MODEL_SYMBOL[k]),
                            customdata=c["n"], hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f}<br>"
                                                             "%{customdata} matches<extra></extra>")
        fig.update_layout(xaxis=dict(title="predicted probability", range=[0, 1]),
                          yaxis=dict(title="observed frequency", range=[0, 1]),
                          legend=dict(orientation="h", y=-0.2, yanchor="top"))
        st.plotly_chart(style_figure(fig, 400, legend_top=False))
        st.caption("Bins with at least 10 test matches.")
    with st.expander("Validation grid (choice of half-life and ridge)"):
        g = pd.DataFrame(met["validation_grid"])
        st.dataframe(g, hide_index=True, column_config={"rps": st.column_config.NumberColumn(format="%.5f"),
                                                        "log_loss": st.column_config.NumberColumn(format="%.5f")})
    ui.limitation("The market is better than the model, as expected: bookmakers see team news, injuries and "
                  "transfers, which goals-only ratings do not. Dixon-Coles is a transparent, reproducible baseline — "
                  "not a betting tool.")
