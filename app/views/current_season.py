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
        ui.hero("Premier League — current season", "Build the inputs first: python -m src.data.football_data_uk, "
                                                 "then python -m src.models.match_outcome.dixon_coles")
        return
    season = met["current"]["season"]
    cur = met["current"]
    ui.page_header(f"Premier League {season}", "Who is on course for what — and how far can a goals-only rating "
                   "model be trusted?",
                   ["football-data.co.uk results · local use only", f"results through {params['fitted_through']}",
                    f"{cur['played']} of {cur['played'] + cur['remaining_fixtures']} matches played"], ("stat", "fd"))
    ui.plain(ctx, "This page uses only real results: goals scored and conceded by every team, weighted towards recent "
                  "matches. From those it estimates each team's attack and defence strength, then plays the rest of "
                  "the season thousands of times to see how often each team finishes where.")

    table, sim = da.match_outcome("current_table.csv"), da.match_outcome("season_simulation.csv")
    ratings, pos = da.match_outcome("current_ratings.csv"), da.match_outcome("position_distribution.csv")
    teams = sorted(table["team"])
    want = ui.focus_team(ctx)
    default = want if want in teams else "Arsenal" if "Arsenal" in teams else teams[0]
    with ui.toolbar("lg"):
        c1, c2 = st.columns([1.2, 2])
        focus = c1.selectbox("Highlight team", teams, index=teams.index(default), key="lg_focus",
                             help="Defaults to the sidebar focus team when it plays in this league.")
        c2.markdown('<p class="ss-side-label">Independent of the event dataset</p>Team strength comes from a '
                    'Dixon-Coles model refitted on every result so far; projections from simulating the remaining '
                    'fixtures.', unsafe_allow_html=True)
    sub = st.tabs([":material/format_list_numbered: Table & projection", ":material/bolt: Team strength",
                   ":material/swords: Matchup explorer", ":material/fact_check: Model evaluation"])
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
    t["Proj. pos"] = t["expected_points"].rank(ascending=False, method="first").astype(int)
    t["Form (last 5)"] = t["team"].map(form)
    me = t[t["team"] == focus].iloc[0]
    fav = t.sort_values("p_title", ascending=False).iloc[0]
    rel = t.sort_values("p_relegation", ascending=False).iloc[0]
    climb = t.assign(gain=t["Pos"] - t["Proj. pos"]).sort_values(["gain", "expected_points"], ascending=False).iloc[0]
    items = [("Title favourite", f"{ui.esc(fav['team'])} · {fav['p_title']:.0%}",
              f"Projected {fav['expected_points']:.0f} points (80 %: {fav['points_p10']:.0f}–{fav['points_p90']:.0f})"),
             (f"{focus} projection", f"{ui.ordinal(me['Proj. pos'])} · {me['expected_points']:.0f} pts",
              f"Now {ui.ordinal(me['Pos'])} on {int(me['points'])} points · top 4 {me['p_top4']:.0%} · "
              f"relegation {me['p_relegation']:.0%}"),
             ("Most at risk of relegation", f"{ui.esc(rel['team'])} · {rel['p_relegation']:.0%}",
              f"Now {ui.ordinal(rel['Pos'])} on {int(rel['points'])} points")]
    if climb["Pos"] > climb["Proj. pos"]:
        items.append(("Biggest projected climb", f"{ui.esc(climb['team'])}: {ui.ordinal(climb['Pos'])} → "
                      f"{ui.ordinal(climb['Proj. pos'])}", "Ratings say the current position undersells them"))
    ui.takeaways(items, title=f"Key findings · {cur['remaining_fixtures']} fixtures left")
    ui.kpis([dict(label=f"{da.short(focus)} · position", value=f"{int(me['Pos'])}",
                  help=f"{int(me['points'])} points from {int(me['played'])} matches"),
             dict(label="Projected points", value=f"{me['expected_points']:.0f}",
                  help=f"80 % of simulations between {me['points_p10']:.0f} and {me['points_p90']:.0f}"),
             dict(label="Title probability", value=f"{me['p_title']:.0%}"),
             dict(label="Top-4 probability", value=f"{me['p_top4']:.0%}"),
             dict(label="Relegation probability", value=f"{me['p_relegation']:.0%}")])

    leader = t.iloc[0]
    with ui.panel(f"{ui.esc(leader['team'])} lead on {int(leader['points'])} points after {int(leader['played'])} "
                  "matches", f"▸ marks {ui.esc(focus)}. Proj. pts, Title, Top 4 and Relegation come from the season "
                  "simulation.", key="lg_table"):
        view = t[["Pos", "team", "played", "won", "drawn", "lost", "goal_diff", "points",
                  "Form (last 5)", "expected_points", "p_title", "p_top4", "p_relegation"]].rename(columns={
            "team": "Team", "played": "P", "won": "W", "drawn": "D", "lost": "L", "goal_diff": "GD", "points": "Pts",
            "expected_points": "Proj. pts", "p_title": "Title", "p_top4": "Top 4", "p_relegation": "Relegation"})
        view["Team"] = ["▸ " + x if x == focus else x for x in view["Team"]]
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
        with ui.panel(f"{ui.esc(da.short(focus))} projected to finish on {me['expected_points']:.0f} points",
                      f"Dot = mean of simulations, bar = 10th–90th percentile; {ui.esc(focus)} in blue.",
                      key="lg_proj"):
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
        order = sim.sort_values("expected_points", ascending=False)["team"].tolist()
        z = pos.set_index(pos.columns[0]).loc[order]
        mode_col = z.loc[focus].astype(float).idxmax()
        with ui.panel(f"{ui.esc(da.short(focus))} finish {ui.ordinal(int(mode_col))} most often "
                      f"({float(z.loc[focus, mode_col]):.0%} of simulations)",
                      "Share of simulated seasons that end with each team in each position.", key="lg_heat"):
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
    n = len(ratings)
    att, dfn = ratings.sort_values("attack", ascending=False).iloc[0], ratings.sort_values("defence", ascending=False).iloc[0]
    me = ratings[ratings["team"] == focus].iloc[0]
    rank = int(ratings["net_rating"].rank(ascending=False, method="min")[ratings["team"] == focus].iloc[0])
    ui.takeaways([
        ("Best attack", ui.esc(att["team"]), f"{att['exp_goals_for_vs_avg']:.2f} goals per match vs an average team"),
        ("Best defence", ui.esc(dfn["team"]),
         f"{dfn['exp_goals_against_vs_avg']:.2f} conceded per match vs an average team"),
        (f"{focus} overall", f"{ui.ordinal(rank)} of {n} by net rating",
         f"Net {me['net_rating']:+.2f} · {me['exp_goals_for_vs_avg']:.2f} for, {me['exp_goals_against_vs_avg']:.2f} "
         "against per match vs an average team"),
    ], title="Key findings · Dixon-Coles ratings")
    l, r = st.columns([1.2, 1])
    with l:
        with ui.panel(f"{ui.esc(da.short(focus))}: attack {me['attack']:+.2f}, defence {me['defence']:+.2f} "
                      "(0 = league average)", "Log-goal scale: +0.20 attack ≈ 22 % more goals than an average team "
                      "against the same opponent. ◆ = promoted this season (includes the shared promoted-team offset).",
                      key="lg_rate"):
            fig = go.Figure()
            for promoted, sym in [(False, "circle"), (True, "diamond")]:
                d = ratings[ratings["promoted_this_season"] == promoted]
                fig.add_trace(go.Scatter(
                    x=d["attack"], y=d["defence"], mode="markers+text", text=[da.short(t) for t in d["team"]],
                    textposition="top center",
                    textfont=dict(size=10, color=[INK if t == focus else INK2 for t in d["team"]]),
                    marker=dict(size=[15 if t == focus else 10 for t in d["team"]], symbol=sym,
                                color=[BLUE if t == focus else MUTED for t in d["team"]],
                                line=dict(color=SURFACE, width=2)),
                    name="promoted this season" if promoted else "other teams",
                    customdata=d[["team", "net_rating"]].to_numpy(),
                    hovertemplate="<b>%{customdata[0]}</b><br>attack %{x:+.2f}<br>defence %{y:+.2f}<br>"
                                  "net %{customdata[1]:+.2f}<extra></extra>"))
            fig.add_hline(y=0, line_color=GRID)
            fig.add_vline(x=0, line_color=GRID)
            fig.update_layout(xaxis_title="attack (log scale, 0 = league average)",
                              yaxis_title="defence (higher = concedes less)")
            st.plotly_chart(style_figure(fig, 500))
    with r:
        with ui.panel("Expected goals per match vs an average team",
                      f"Model goals averaged over home and away. Home advantage multiplies the home side's expected "
                      f"goals by {np.exp(params['home']):.2f}; time-decay half-life {params['half_life_days']:.0f} days; "
                      f"ridge λ = {params['ridge']:g}.", key="lg_rtab"):
            t = ratings[["team", "exp_goals_for_vs_avg", "exp_goals_against_vs_avg", "net_rating"]].rename(columns={
                "team": "Team", "exp_goals_for_vs_avg": "Goals for", "exp_goals_against_vs_avg": "Goals against",
                "net_rating": "Net rating"})
            st.dataframe(t, hide_index=True, height=500, column_config={
                c: st.column_config.NumberColumn(format="%.2f") for c in ["Goals for", "Goals against"]} | {
                "Net rating": st.column_config.NumberColumn(format="%+.2f")})

    cur = results[results["season"] == season]
    if cur["home_xg"].notna().any():
        rows = []
        for side, other in (("home", "away"), ("away", "home")):
            rows.append(cur.assign(team=cur[f"{side}_team"], xg=cur[f"{side}_xg"], xga=cur[f"{other}_xg"],
                                   gf=cur[f"{side}_goals"], ga=cur[f"{other}_goals"])[["team", "xg", "xga", "gf", "ga"]])
        x = pd.concat(rows).groupby("team").agg(matches=("gf", "size"), xg=("xg", "mean"), xga=("xga", "mean"),
                                                 gf=("gf", "mean"), ga=("ga", "mean")).reset_index()
        x = x.sort_values("xg", ascending=False)
        with ui.panel(f"Highest published xG per match: {ui.esc(x.iloc[0]['team'])} ({x.iloc[0]['xg']:.2f})",
                      "xG for and against per match as published in the football-data.co.uk file.", key="lg_xg"):
            fig = go.Figure()
            fig.add_trace(go.Bar(x=x["team"], y=x["xg"], name="xG for / match", marker_color=BLUE,
                                 marker_line_width=0))
            fig.add_trace(go.Bar(x=x["team"], y=x["xga"], name="xG against / match", marker_color=ORANGE,
                                 marker_line_width=0))
            fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, yaxis_title="xG per match")
            fig.update_xaxes(tickangle=-40)
            st.plotly_chart(style_figure(fig, 380))
        ui.limitation("xG values as published in the football-data.co.uk file; the provider and model are not stated "
                      "there. They are not produced by SquadSync and are not used by the Dixon-Coles model.")


def matchup_tab(params, results, season, teams, focus):
    with ui.toolbar("mu"):
        c1, c2, c3 = st.columns([1, 1, 1.6])
        home = c1.selectbox("Home team", teams, index=teams.index(focus), key="mu_home")
        away_opts = [t for t in teams if t != home]
        away = c2.selectbox("Away team", away_opts, key=f"mu_away_{home}")
        c3.markdown(f'<p class="ss-side-label">What this is</p>What the model expects if these teams met now, using '
                    f'ratings as of {params["fitted_through"]}. A rating comparison — not a fixture prediction (no team '
                    'news, no lineups).', unsafe_allow_html=True)
    promoted = set(params.get("promoted_current_season", []))
    lam, mu = expected_goals(params, [home], [away], [home in promoted], [away in promoted])
    grid = score_matrix(lam, mu, params["rho"])[0]
    p = outcome_probs(grid[None])[0]
    sh, sa = da.short(home), da.short(away)
    ui.kpis([dict(label=f"{sh} win", value=f"{p[0]:.0%}"), dict(label="Draw", value=f"{p[1]:.0%}"),
             dict(label=f"{sa} win", value=f"{p[2]:.0%}"),
             dict(label=f"{sh} goals (mean)", value=f"{lam[0]:.2f}",
                  help="Model-expected goals for the home team (Poisson mean of the Dixon-Coles rating model, not "
                       "shot-based xG)"),
             dict(label=f"{sa} goals (mean)", value=f"{mu[0]:.2f}",
                  help="Model-expected goals for the away team (Poisson mean of the Dixon-Coles rating model, not "
                       "shot-based xG)")])

    fav = (f"{ui.esc(sh)} favoured" if p[0] > max(p[1], p[2]) else f"{ui.esc(sa)} favoured" if p[2] > max(p[0], p[1])
           else "A draw is the single most likely result")
    flat = [(i, j, grid[i, j]) for i in range(grid.shape[0]) for j in range(grid.shape[1])]
    top = sorted(flat, key=lambda t: -t[2])[:6]
    with ui.panel(f"{fav} · most likely scoreline {top[0][0]}–{top[0][1]} ({top[0][2]:.0%})",
                  "Win / draw / win probabilities from the Dixon-Coles score grid.", key="mu_bar"):
        fig = go.Figure()
        for val, name, color in [(p[0], f"{home} win", BLUE), (p[1], "Draw", MUTED), (p[2], f"{away} win", ORANGE)]:
            fig.add_trace(go.Bar(x=[val], y=[""], orientation="h", name=name, marker_color=color, marker_line_width=0,
                                 text=[f"{name} {val:.0%}"], textposition="inside", insidetextanchor="middle",
                                 textfont=dict(color="#ffffff"), hovertemplate=f"{name}: {val:.1%}<extra></extra>"))
        fig.update_layout(barmode="stack", xaxis=dict(range=[0, 1], visible=False), yaxis=dict(visible=False),
                          showlegend=False, bargap=0.1)
        st.plotly_chart(style_figure(fig, 90))

    l, r = st.columns([1.2, 1])
    with l:
        with ui.panel("Scoreline probabilities", f"Rows = {ui.esc(home)} goals, columns = {ui.esc(away)} goals; "
                      "darker = more likely.", key="mu_grid"):
            n = 7
            g = grid[:n, :n]
            fig = go.Figure(go.Heatmap(z=g, x=[str(i) for i in range(n)], y=[str(i) for i in range(n)],
                                       colorscale=SEQ, xgap=2, ygap=2,
                                       colorbar=dict(title="P", tickformat=".0%", tickfont=dict(color=INK2)),
                                       hovertemplate=f"{sh} %{{y}} – %{{x}} {sa}: %{{z:.1%}}<extra></extra>"))
            fig.update_layout(xaxis_title=f"{away} goals", yaxis_title=f"{home} goals", yaxis=dict(autorange="reversed"))
            st.plotly_chart(style_figure(fig, 400))
    with r:
        with ui.panel("Most likely scorelines", key="mu_top"):
            st.dataframe(pd.DataFrame([{"Score": f"{i}–{j}", "Probability": v} for i, j, v in top]), hide_index=True,
                         column_config={"Probability": st.column_config.ProgressColumn(
                             min_value=0, max_value=float(top[0][2]), format="percent")})
            played = results[(results["season"] == season) & (results["home_team"] == home)
                             & (results["away_team"] == away)]
            if len(played):
                r0 = played.iloc[0]
                ui.evidence([f"Already played this season on {str(r0['date'])[:10]}: <b>{home} {int(r0['home_goals'])}–"
                             f"{int(r0['away_goals'])} {away}</b>. The model's ratings include that result."])
            else:
                st.caption("This home/away pairing has not been played yet this season.")


def _vs_dc(o, k):
    """Verdict for model k relative to Dixon-Coles on RPS, with a plain headline."""
    ci = o[k]["diff_vs_dixon_coles_ci95"]["rps"]
    v = ui.verdict(ci, higher_is_better=False)
    head = {"better": f"{MODEL_NAME[k].split(' (')[0]} is better", "worse": "Dixon-Coles is better",
            "tied": "No reliable difference"}[v]
    return v, ci, head


def evaluation_tab(met):
    test = met["test"]
    o = test["overall"]
    items = []
    for k, label in [("market_average_odds", "Model vs bookmaker market"), ("base_rate", "Model vs base rate"),
                     ("independent_poisson", "Low-score correction (ρ)")]:
        if k in o:
            v, ci, head = _vs_dc(o, k)
            if k == "independent_poisson":
                head = "Indistinguishable from ρ = 0" if v == "tied" else head
            items.append((label, head, f"RPS {o[k]['rps']:.4f} vs Dixon-Coles {o['dixon_coles']['rps']:.4f} · Δ "
                                       f"{ui.fmt_ci(ci, 4)}"))
    items.append(("Test size", f"{test['n_matches']:,} matches", f"Seasons {', '.join(met['protocol']['test_seasons'])}"
                               ", forecast one week at a time"))
    ui.takeaways(items, title="Key findings · rolling forecast evaluation")

    rows = []
    for k, r in o.items():
        ci = r.get("diff_vs_dixon_coles_ci95", {}).get("rps")
        rows.append({"Model": MODEL_NAME[k], "RPS": r["rps"], "Log loss": r["log_loss"], "Brier": r["brier"],
                     "Accuracy": r["accuracy"], "Δ RPS vs Dixon-Coles (95% CI)": ui.fmt_ci(ci, 4) if ci else "—"})
    best = min(o, key=lambda k: o[k]["rps"])
    with ui.panel(f"Lowest error: {MODEL_NAME[best]} (RPS {o[best]['rps']:.4f})",
                  f"Before every calendar week the model is refitted on earlier matches only "
                  f"({met['protocol']['window_days']}-day window) and predicts that week. Half-life "
                  f"{met['selected']['half_life_days']:.0f} days and ridge {met['selected']['ridge']:g} were chosen on "
                  f"validation seasons {', '.join(met['protocol']['validation_seasons'])}. Lower RPS / log loss / "
                  "Brier is better.", key="ev_table"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            **{c: st.column_config.NumberColumn(format="%.4f") for c in ["RPS", "Log loss", "Brier"]},
            "Accuracy": st.column_config.NumberColumn(format="percent")})
        lines = []
        for k in ("base_rate", "independent_poisson", "market_average_odds"):
            v, ci, _ = _vs_dc(o, k)
            lines.append(f"{MODEL_NAME[k]} vs Dixon-Coles (RPS): {ui.verdict_html(v)} "
                         f"<span style='color:{INK2}'>Δ {ui.fmt_ci(ci, 4)}</span>")
        lines.append(f"Average fitted ρ = {test['mean_rho']:+.3f} and the ρ = 0 ablation is "
                     f"{'indistinguishable' if _vs_dc(o, 'independent_poisson')[0] == 'tied' else 'different'}"
                     ": the low-score correction barely matters for H/D/A probabilities here. Mean home advantage: "
                     f"the home side's expected goals are multiplied by {np.exp(test['mean_home_adv']):.2f}.")
        ui.evidence(lines)

    l, r = st.columns(2)
    with l:
        seasons = list(test["by_season"])
        with ui.panel("RPS by season", f"Lower = better. The last season is partial ({met['current']['played']} "
                      "matches).", key="ev_season"):
            fig = go.Figure()
            for k in ("dixon_coles", "independent_poisson", "market_average_odds", "base_rate"):
                fig.add_trace(go.Scatter(x=seasons, y=[test["by_season"][s][k]["rps"] for s in seasons],
                                         name=MODEL_NAME[k], mode="lines+markers",
                                         line=dict(color=MODEL_COLOR[k], width=2),
                                         marker=dict(size=9, symbol=MODEL_SYMBOL[k]),
                                         hovertemplate=MODEL_NAME[k] + "<br>%{x}: RPS %{y:.4f}<extra></extra>"))
            fig.update_layout(yaxis_title="mean RPS (lower = better)", legend=dict(orientation="h", y=-0.2, yanchor="top"))
            st.plotly_chart(style_figure(fig, 400 + 54, legend_top=False))
    with r:
        with ui.panel("Calibration: predicted vs observed frequency", "Bins with at least 10 test matches; on the "
                      "diagonal = well calibrated.", key="ev_cal"):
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
    with ui.details("Validation grid (choice of half-life and ridge)"):
        g = pd.DataFrame(met["validation_grid"])
        st.dataframe(g, hide_index=True, column_config={"rps": st.column_config.NumberColumn(format="%.5f"),
                                                        "log_loss": st.column_config.NumberColumn(format="%.5f")})
    if _vs_dc(o, "market_average_odds")[0] == "better":
        ui.limitation("The market is better than the model, as expected: bookmakers see team news, injuries and "
                      "transfers, which goals-only ratings do not. Dixon-Coles is a transparent, reproducible baseline "
                      "— not a betting tool.")
    else:
        ui.limitation("Bookmakers see team news, injuries and transfers, which goals-only ratings do not. Dixon-Coles "
                      "is a transparent, reproducible baseline — not a betting tool.")
