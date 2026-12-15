"""Current season of the big five leagues: table, Dixon-Coles ratings, simulation, matchups and model evaluation.

Uses football-data.co.uk results (local only) and artifacts/match_outcome/ (Premier League) or
artifacts/match_outcome/{league}/ from python -m src.models.match_outcome.dixon_coles --all-leagues.
Independent of the event dataset.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.models.match_outcome.dixon_coles import expected_goals, outcome_probs, score_matrix
from src.viz.pitch import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, SEQ, SERIES, SURFACE, style_figure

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
    keys = da.leagues_with_model()
    if not keys:
        ui.hero("Title race — current season", "Build the inputs first: python -m src.data.football_data_uk "
                "--all-leagues, then python -m src.models.match_outcome.dixon_coles --all-leagues")
        return
    want = ui.focus_team(ctx)
    home = next((k for k in keys if want in set(da.match_outcome("current_table.csv", k)["team"])), keys[0])
    league = ui.sticky_choice("lg_league", keys, home)       # read before the header; the pills are drawn below
    lname = da.LEAGUE_NAMES[league]
    met, params, results = (da.match_outcome("metrics.json", league), da.match_outcome("params.json", league),
                            da.results(league))
    if params is None or results is None:
        ui.hero(f"{lname} — current season", f"Rebuild: python -m src.models.match_outcome.dixon_coles --league "
                f"{league}")
        return
    season = met["current"]["season"]
    cur = met["current"]
    ui.page_header(f"{lname} {season}", "Who is on course for what — and how far can a goals-only rating model be "
                   "trusted?",
                   ["football-data.co.uk results · local use only", f"results through {params['fitted_through']}",
                    f"{cur['played']} of {cur['played'] + cur['remaining_fixtures']} matches played"], ("stat", "fd"))
    ui.plain(ctx, "This page uses only real results: goals scored and conceded by every team, weighted towards recent "
                  "matches. From those it estimates each team's attack and defence strength, then plays the rest of "
                  "the season thousands of times to see how often each team finishes where.")

    table, sim = da.match_outcome("current_table.csv", league), da.match_outcome("season_simulation.csv", league)
    ratings, pos = (da.match_outcome("current_ratings.csv", league),
                    da.match_outcome("position_distribution.csv", league))
    teams = sorted(table["team"])
    default = want if want in teams else table.iloc[0]["team"]          # else the current leader
    fkey = f"lg_focus_{league}"
    if st.session_state.get(fkey) not in teams:     # preset here, not via index=, so a jump from Home raises no warning
        st.session_state[fkey] = default
    with ui.toolbar("lg"):
        if len(keys) > 1:
            st.pills("League", keys, format_func=da.LEAGUE_NAMES.get, key="lg_league")
        c1, c2 = st.columns([1.2, 2])
        focus = c1.selectbox("Highlight team", teams, key=fkey,
                             help="Defaults to the sidebar focus team when it plays in this league, otherwise the "
                                  "current leader.")
        fan = ui.is_fan()
        if not fan:
            c2.markdown('<p class="ss-side-label">Independent of the event dataset</p>Team strength comes from a '
                        'Dixon-Coles model refitted on every result so far; projections from simulating the remaining '
                        'fixtures.', unsafe_allow_html=True)
    labels = [":material/format_list_numbered: Table & projection", ":material/show_chart: Title race over time",
              ":material/bolt: Team strength", ":material/swords: Matchup explorer"]
    sub = st.tabs(labels if fan else labels + [":material/fact_check: Model evaluation"])   # fans: the check in one line
    with sub[0]:
        table_tab(table, sim, pos, results, season, focus, cur, lname)
    with sub[1]:
        race_tab(league, lname, focus, ctx.get("coach", True))
    with sub[2]:
        strength_tab(ratings, results, season, focus, params)
    with sub[3]:
        matchup_tab(params, results, season, teams, focus, league)
    if fan:
        with sub[0]:
            _fan_check(met)
    else:
        with sub[4]:
            evaluation_tab(met, keys)


def _fan_check(met):
    """Fans: the model evaluation in one plain sentence (Analyst view: the Model evaluation tab)."""
    t = met.get("test", {}).get("overall", {})
    dc, mk, br = t.get("dixon_coles"), t.get("market_average_odds"), t.get("base_rate")
    if not (dc and mk and br):
        return
    n = met["test"].get("n_matches")
    with st.expander("How good is this model?", icon=":material/fact_check:"):
        st.markdown(f'<div class="ss-note">Tested on {n:,} matches it had not seen: clearly better than guessing from '
                    "how often home wins, draws and away wins happen, and clearly behind the bookmakers, who also know "
                    "about injuries, transfers and team news (ranked probability score, lower = better: model "
                    f"{dc['rps']:.3f}, bookmakers {mk['rps']:.3f}, guessing {br['rps']:.3f}).</div>",
                    unsafe_allow_html=True)


def _zones(cur, n):
    """Relegation places of this league (direct, play-off) and a plain description of them."""
    rel, po = cur.get("relegated_places", 3), cur.get("playoff_places", 0)
    text = f"bottom {rel} relegated" + (f", {ui.ordinal(n - rel)} to a relegation play-off" if po else "")
    return rel, po, text


def table_tab(table, sim, pos, results, season, focus, cur, lname="Premier League"):
    form = _form(results, season)
    n = len(table)
    rel_n, po_n, zone_text = _zones(cur, n)
    if "p_playoff" not in sim:                      # artifact built before play-off places were modelled
        sim = sim.assign(p_playoff=0.0)
    t = table.merge(sim[["team", "expected_points", "points_p10", "points_p90", "p_title", "p_top4", "p_relegation",
                         "p_playoff"]], on="team")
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
              f"Now {ui.ordinal(rel['Pos'])} on {int(rel['points'])} points · {lname}: {zone_text}")]
    if climb["Pos"] > climb["Proj. pos"]:
        items.append(("Biggest projected climb", f"{ui.esc(climb['team'])}: {ui.ordinal(climb['Pos'])} → "
                      f"{ui.ordinal(climb['Proj. pos'])}", "Ratings say the current position undersells them"))
    ui.takeaways(items, title=f"Key findings · {cur['remaining_fixtures']} fixtures left")
    ui.kpis([dict(label=f"{da.short(focus)} · position", value=f"{int(me['Pos'])}",
                  help=f"{int(me['points'])} points from {int(me['played'])} matches"),
             dict(label="Projected points", value=f"{me['expected_points']:.0f}",
                  help=f"80 % of simulations between {me['points_p10']:.0f} and {me['points_p90']:.0f}"),
             dict(label="Title probability", value=ui.chance(me['p_title'])),
             dict(label="Top-4 probability", value=ui.chance(me['p_top4'])),
             dict(label="Relegation probability", value=ui.chance(me['p_relegation']),
                  help=f"Finishing in the bottom {rel_n} (relegated directly)."
                       + (f" Chance of the play-off place ({ui.ordinal(n - rel_n)}): {me['p_playoff']:.0%}; the "
                          "play-off itself is not simulated." if po_n else ""))])

    leader = t.iloc[0]
    with ui.panel(f"{ui.esc(leader['team'])} lead on {int(leader['points'])} points after {int(leader['played'])} "
                  "matches", f"▸ marks {ui.esc(focus)}. Proj. pts, Title, Top 4 and Relegation come from the season "
                  "simulation.", key="lg_table"):
        cols = ["Pos", "team", "played", "won", "drawn", "lost", "goal_diff", "points", "Form (last 5)",
                "expected_points", "p_title", "p_top4", "p_relegation"] + (["p_playoff"] if po_n else [])
        view = t[cols].rename(columns={
            "team": "Team", "played": "P", "won": "W", "drawn": "D", "lost": "L", "goal_diff": "GD", "points": "Pts",
            "expected_points": "Proj. pts", "p_title": "Title", "p_top4": "Top 4", "p_relegation": "Relegation",
            "p_playoff": "Play-off"})
        view["Team"] = ["▸ " + x if x == focus else x for x in view["Team"]]
        px = {"Pos": 44, "P": 40, "W": 40, "D": 40, "L": 40, "GD": 48, "Pts": 48}
        st.dataframe(view, hide_index=True, height=35 * (n + 1) + 3, column_config={
            **{c: st.column_config.NumberColumn(width=w) for c, w in px.items()},
            "Team": st.column_config.TextColumn(width=175),
            "Form (last 5)": st.column_config.TextColumn(width=110),
            "Proj. pts": st.column_config.NumberColumn(format="%.0f", width=72),
            "Title": st.column_config.NumberColumn(format="percent", width=80),
            "Top 4": st.column_config.NumberColumn(format="percent", width=80),
            "Relegation": st.column_config.NumberColumn(format="percent", width=84,
                                                        help=f"Bottom {rel_n}: relegated directly"),
            "Play-off": st.column_config.NumberColumn(format="percent", width=72,
                                                      help=f"{ui.ordinal(n - rel_n)}: relegation play-off (its result "
                                                           "is not simulated)")})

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
    h2h = (f" {lname} breaks ties on head-to-head results first, so near-level positions can differ from the real "
           "rules." if cur.get("head_to_head_first") else "")
    ui.limitation(f"{cur['simulation_note'].capitalize()}.{h2h} {cur['remaining_fixtures']} remaining fixtures; no "
                  "fixture-date, injury or transfer information is used, and points deductions are not included. "
                  "Top 4 is a position band, not a claim about European places.")


RACE_METRICS = {"Title": ("p_title", "title"), "Top 4": ("p_top4", "top4"),
                "Relegation": ("p_relegation", "relegation")}


def _race_lines(h, col, focus, max_lines=6):
    """Clubs worth a line: at least 5 % at some point, the highest now first; the highlighted club always."""
    last = h[h["snapshot"] == h["snapshot"].max()].set_index("team")
    peak = h.groupby("team")[col].max()
    keep = last.loc[peak[peak >= 0.05].index, col].sort_values(ascending=False).index[:max_lines].tolist()
    if focus in peak.index and focus not in keep and peak[focus] > 0:
        keep.append(focus)
    # colour follows the club, in a fixed order (table position at the last snapshot), not the metric's ranking
    return sorted(keep, key=lambda t: last.loc[t, "position_now"])


def race_tab(league, lname, focus, coach=True):
    hist = da.match_outcome("title_race_history.csv", league)
    val = da.match_outcome("title_race_validation.json")
    if hist is None:
        st.info("Build it first (local only): `python -m src.models.match_outcome.title_race_history --all-leagues`",
                icon=":material/build:")
        return
    seasons = sorted(hist["season"].unique(), reverse=True)
    current = hist.loc[hist["current"], "season"].max() if hist["current"].any() else None
    with ui.toolbar("race"):
        c1, c2 = st.columns([1.3, 1])
        skey = f"tr_season_{league}"
        season = ui.sticky_choice(skey, seasons, seasons[0])
        c1.pills("Season", seasons, key=skey,
                 format_func=lambda x: f"{x} (now)" if x == current else x)
        metric = ui.sticky_choice("tr_metric", list(RACE_METRICS), "Title")
        c2.pills("Chance of", list(RACE_METRICS), key="tr_metric")
    col, ev = RACE_METRICS[metric]
    h = hist[hist["season"] == season].copy()
    h["snapshot"] = pd.to_datetime(h["snapshot"])
    snaps = sorted(h["snapshot"].unique())
    first, last = h[h["snapshot"] == snaps[0]].set_index("team"), h[h["snapshot"] == snaps[-1]].set_index("team")
    finished = season != current
    story = next((c for c in (val or {}).get("champions", []) if c["league"] == league and c["season"] == season),
                 None)

    # ---- headline and key findings ----
    change = (last[col] - first[col]).sort_values()
    lead = last[col].idxmax()
    if finished and story and ev == "title":
        champ = story["champion"]
        title = (f"{ui.esc(champ)} won {lname} {season}: {ui.chance(story['preseason_p_title'])} before the season"
                 + (f", favourite for good from {pd.Timestamp(story['favourite_from_date']):%d %b %Y}"
                    if story["favourite_from_date"] else ""))
    elif finished:
        title = f"{lname} {season}: chance of {metric.lower()} week by week, as the model saw it at the time"
    else:
        title = (f"{ui.esc(lead)}: {ui.chance(first.loc[lead, col])} before the season, "
                 f"{ui.chance(last.loc[lead, col])} now ({metric.lower()})")
    items = [("Biggest rise", f"{ui.esc(change.index[-1])} {ui.chance(first.loc[change.index[-1], col])} → "
              f"{ui.chance(last.loc[change.index[-1], col])}", f"Chance of {metric.lower()}, first week to "
              + ("last week" if finished else "now")),
             ("Biggest fall", f"{ui.esc(change.index[0])} {ui.chance(first.loc[change.index[0], col])} → "
              f"{ui.chance(last.loc[change.index[0], col])}", f"Chance of {metric.lower()}, first week to "
              + ("last week" if finished else "now"))]
    fav = h.loc[h.groupby("snapshot")[col].idxmax()].set_index("snapshot")["team"]
    since = next((i for i in range(len(snaps)) if (fav.loc[snaps[i]:] == fav.iloc[-1]).all()), 0)
    items.append(("Top of this chart", ui.esc(fav.iloc[-1]),
                  f"Highest {metric.lower()} chance in every week since {pd.Timestamp(snaps[since]):%d %b %Y}"
                  + (f" ({len(snaps) - since} of {len(snaps)} weeks)" if since else " (all season)")))
    if focus in last.index:
        items.append((f"{focus}", f"{ui.chance(first.loc[focus, col])} → {ui.chance(last.loc[focus, col])}",
                      f"Chance of {metric.lower()}; now {ui.ordinal(int(last.loc[focus, 'position_now']))} on "
                      f"{int(last.loc[focus, 'points'])} points"
                      + (f", finished {ui.ordinal(int(last.loc[focus, 'final_pos']))}" if finished else "")))
    ui.takeaways(items, title=f"Key findings · {len(snaps)} weekly snapshots")

    # ---- the chart ----
    lines = _race_lines(h, col, focus)
    with ui.panel(title, "Before every week, the model is refitted on the results so far only and the rest of the "
                  "season is simulated (4,000 runs a week; the last point of the current season uses the main page's "
                  "20,000). Hover for the table at that moment." + (" The last point is the final week before the "
                  "end of the season." if finished else ""), key="tr_chart"):
        fig = go.Figure()
        for i, t in enumerate(lines):
            d = h[h["team"] == t].sort_values("snapshot")
            mine = t == focus
            color = SERIES[i % len(SERIES)] if len(lines) <= len(SERIES) else (BLUE if mine else MUTED)
            fig.add_trace(go.Scatter(
                x=d["snapshot"], y=d[col], mode="lines+markers", name=t,
                line=dict(color=color, width=3.5 if mine else 2), marker=dict(size=5 if mine else 4),
                customdata=np.stack([[ui.ordinal(int(x)) for x in d["position_now"]], d["points"], d["played"]], 1),
                hovertemplate=f"{ui.esc(t)}: %{{y:.0%}} · %{{customdata[0]}}, %{{customdata[1]}} pts after "
                              "%{customdata[2]} games<extra></extra>"))
        fig.update_layout(yaxis=dict(title=f"chance of {metric.lower()}", tickformat=".0%", range=[-0.02, 1.02]),
                          xaxis_title="week (results before that Monday only)", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.22, yanchor="top"))
        st.plotly_chart(style_figure(fig, 440, legend_top=False))
        hidden = h["team"].nunique() - len(lines)
        if hidden:
            st.caption(f"{hidden} other clubs never reached 5 % and are not drawn"
                       + (f"; {ui.esc(focus)} is drawn with a thicker line." if focus in lines else "."))

    # ---- were these odds any good? (finished seasons only) ----
    if not val:
        return
    e = val["events"][ev]
    rel = pd.DataFrame(e["reliability"])
    band = rel[(rel["mean_predicted"] >= 0.7) & (rel["mean_predicted"] < 0.9)]
    lo, hi = e["diff_ci95"]
    v = ui.verdict([lo, hi], higher_is_better=False)
    plain = {"better": "more accurate than", "worse": "less accurate than",
             "tied": "not clearly different from"}[v]
    lines_ev = []
    if len(band):
        b = band.iloc[0]
        lines_ev.append(f"<b>Were these odds any good?</b> In {val['league_seasons']} finished seasons "
                        f"({', '.join(da.LEAGUE_NAMES[k] for k in val['leagues'])}; 2023/24–2025/26), when the model "
                        f"gave a club about {b['mean_predicted']:.0%} for {metric.lower()}, it happened "
                        f"{b['observed']:.0%} of the time ({int(b['n']):,} club-weeks).")
    lines_ev.append(f"Against a version that only reads the table (every club equally strong), the ratings are "
                    f"<b>{plain}</b> it for {metric.lower()} (Brier {e['brier_model']:.4f} vs "
                    f"{e['brier_equal_strength']:.4f}; better in {e['seasons_model_better']} of "
                    f"{val['league_seasons']} seasons).")
    ui.evidence(lines_ev)
    if coach:
        race_validation(val, ev, metric)


def race_validation(val, ev, metric):
    rows = []
    for k, label in (("title", "Title"), ("top4", "Top 4"), ("relegation", "Relegation (direct)")):
        e = val["events"][k]
        v = ui.verdict(e["diff_ci95"], higher_is_better=False)
        rows.append({"Event": label, "Brier · model": e["brier_model"],
                     "Brier · table only": e["brier_equal_strength"],
                     "Δ model − table only (95 % CI)": ui.fmt_ci(e["diff_ci95"], 4),
                     "Verdict": {"better": "model better", "worse": "table only better",
                                 "tied": "not distinguishable"}[v],
                     "Seasons model better": f"{e['seasons_model_better']} / {val['league_seasons']}"})
    l, r = st.columns([1.25, 1])
    with l:
        with ui.panel("Replayed odds against the final tables",
                      f"{val['snapshots']:,} weekly snapshots of {val['league_seasons']} finished league-seasons, each "
                      "using only earlier results. Lower Brier is better; the interval resamples whole seasons, "
                      "because the weeks of one season are strongly linked.", key="tr_val"):
            st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
                c: st.column_config.NumberColumn(format="%.4f") for c in ("Brier · model", "Brier · table only")})
            pairs = (("title", "Title"), ("top4", "Top 4"), ("relegation", "Relegation"))
            by = pd.DataFrame([{"League": da.LEAGUE_NAMES[k],
                                **{c: v for e, lab in pairs for c, v in (
                                    (f"{lab} · model", val["events"][e]["by_league"][k]["model"]),
                                    (f"{lab} · table only", val["events"][e]["by_league"][k]["equal"]))}}
                               for k in val["leagues"]])
            st.caption("Brier by league (three seasons each, so no intervals):")
            st.dataframe(by, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.4f")
                                                             for c in by.columns if c != "League"})
    with r:
        rel = pd.DataFrame(val["events"][ev]["reliability"])
        with ui.panel(f"Calibration · chance of {metric.lower()}", "Predicted vs observed share, all club-weeks; on "
                      "the diagonal = honest probabilities. Dot size = number of club-weeks.", key="tr_cal"):
            fig = go.Figure()
            fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(color=INK2, width=1), name="perfect",
                            hoverinfo="skip")
            fig.add_scatter(x=rel["mean_predicted"], y=rel["observed"], mode="markers+lines", name="model",
                            line=dict(color=BLUE, width=2),
                            marker=dict(size=np.clip(np.sqrt(rel["n"]) * 0.9, 7, 26), color=BLUE,
                                        line=dict(color=SURFACE, width=2)),
                            customdata=rel["n"], hovertemplate="predicted %{x:.0%}<br>happened %{y:.0%}<br>"
                                                               "%{customdata:,} club-weeks<extra></extra>")
            fig.update_layout(xaxis=dict(title="predicted chance", tickformat=".0%", range=[-0.02, 1.02]),
                              yaxis=dict(title="share that happened", tickformat=".0%", range=[-0.02, 1.02]),
                              showlegend=False)
            st.plotly_chart(style_figure(fig, 400))
    with ui.details("How early did the model see each champion?"):
        st.dataframe(pd.DataFrame([{
            "League": da.LEAGUE_NAMES[c["league"]], "Season": c["season"], "Champion": c["champion"],
            "Pre-season chance": c["preseason_p_title"], "Pre-season favourite": c["preseason_favourite"],
            "Favourite for good from": c["favourite_from_date"] or "—",
            "Matches played then": c["favourite_from_matches_played"],
            "Lowest chance": c["lowest_p_title"]} for c in val["champions"]]), hide_index=True, column_config={
            "Pre-season chance": st.column_config.NumberColumn(format="percent"),
            "Lowest chance": st.column_config.NumberColumn(format="percent")})
    ui.limitation("Final positions use points, goal difference and goals; La Liga and Serie A really use head-to-head "
                  "first, and deductions are not included. Ratings know only goals, so injuries, transfers and "
                  "managers changing appear only as results change. Only three finished seasons per league: the "
                  "league-by-league numbers are noisy.")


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


def matchup_tab(params, results, season, teams, focus, league="epl"):
    with ui.toolbar("mu"):
        c1, c2, c3 = st.columns([1, 1, 1.6])
        home = c1.selectbox("Home team", teams, index=teams.index(focus), key=f"mu_home_{league}")
        away_opts = [t for t in teams if t != home]
        away = c2.selectbox("Away team", away_opts, key=f"mu_away_{league}_{home}")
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


def across_leagues(keys):
    """The same protocol, tuned and tested separately in every league that has been built."""
    rows, plot = [], []
    for k in keys:
        m = da.match_outcome("metrics.json", k)
        if m is None:
            continue
        o = m["test"]["overall"]
        base_v, mkt_v = _vs_dc(o, "base_rate")[0], _vs_dc(o, "market_average_odds")[0]
        rows.append({"League": da.LEAGUE_NAMES[k], "Test matches": m["test"]["n_matches"],
                     "Dixon-Coles RPS": o["dixon_coles"]["rps"], "Market RPS": o["market_average_odds"]["rps"],
                     "Base-rate RPS": o["base_rate"]["rps"],
                     "Model vs base rate": {"worse": "model better", "better": "base rate better",
                                            "tied": "no reliable difference"}[base_v],
                     "Market vs model": {"better": "market better", "worse": "model better",
                                         "tied": "no reliable difference"}[mkt_v],
                     "Half-life (days)": m["selected"]["half_life_days"], "Ridge λ": m["selected"]["ridge"],
                     "Home goals ×": float(np.exp(m["test"]["mean_home_adv"]))})
        plot.append((da.LEAGUE_NAMES[k], o))
    if len(rows) < 2:
        return
    df = pd.DataFrame(rows)
    n = len(df)
    beat_base = int((df["Model vs base rate"] == "model better").sum())
    behind_mkt = int((df["Market vs model"] == "market better").sum())
    easiest = df.loc[df["Market RPS"].idxmin(), "League"]
    hardest = df.loc[df["Market RPS"].idxmax(), "League"]
    with ui.panel(f"Same model, {n} leagues: beats the base rate in {beat_base} of {n}, behind the market in "
                  f"{behind_mkt} of {n}",
                  "Each league is tuned on its own 2020/21–2022/23 matches and forecast week by week from 2023/24 on "
                  "its own data. Verdicts use the paired 95 % bootstrap interval of the RPS difference; lower RPS is "
                  "better.", key="ev_leagues"):
        fig = go.Figure()
        for mk in ("dixon_coles", "market_average_odds", "base_rate"):
            fig.add_trace(go.Scatter(
                x=[o[mk]["rps"] for _, o in plot], y=[name for name, _ in plot], mode="markers", name=MODEL_NAME[mk],
                marker=dict(size=12, symbol=MODEL_SYMBOL[mk], color=MODEL_COLOR[mk],     # an "x" is drawn by its
                            line=dict(color=MODEL_COLOR[mk] if MODEL_SYMBOL[mk] == "x" else SURFACE, width=2)),  # line
                hovertemplate="%{y}<br>" + MODEL_NAME[mk] + ": RPS %{x:.4f}<extra></extra>"))
        fig.update_layout(xaxis_title="mean RPS on the test seasons (lower = better)",
                          yaxis=dict(autorange="reversed"), legend=dict(orientation="h", y=-0.3, yanchor="top"))
        st.plotly_chart(style_figure(fig, 330, legend_top=False))
        st.dataframe(df, hide_index=True, column_config={
            **{c: st.column_config.NumberColumn(format="%.4f") for c in ["Dixon-Coles RPS", "Market RPS",
                                                                         "Base-rate RPS"]},
            "Half-life (days)": st.column_config.NumberColumn(format="%.0f"),
            "Ridge λ": st.column_config.NumberColumn(format="%g"),
            "Home goals ×": st.column_config.NumberColumn(format="%.2f",
                                                          help="Average fitted home advantage: the home side's "
                                                               "expected goals are multiplied by this")})
        ui.evidence([f"Lowest market error: <b>{easiest}</b>; highest: <b>{hardest}</b>. RPS also depends on how "
                     "lopsided a league's matches are, so this compares how easy the matches were to call, not the "
                     "quality of the leagues.",
                     "The independent-Poisson ablation (ρ = 0) is shown per league in the table above when that league "
                     "is selected."])


def evaluation_tab(met, keys=("epl",)):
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
    if len(keys) > 1:
        across_leagues(keys)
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
