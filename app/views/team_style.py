"""Team style comparison: league percentiles, a style map and form, from per-match event aggregates."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import BLUE, GRID, INK, INK2, MUTED, ORANGE, SURFACE, style_figure

# (column, label, higher_is_more_of_the_label)
METRICS = {
    "In possession": [
        ("pass_share", "Possession (pass share %)", True),
        ("pass_accuracy", "Pass accuracy %", True),
        ("long_pass_share", "Long-pass share %", True),
        ("final_third_passes", "Final-third passes", True),
        ("wide_final_third_share", "Width (wide final-third share %)", True),
        ("crosses", "Crosses", True),
        ("through_balls", "Through balls", True),
    ],
    "Out of possession": [
        ("ppda", "Pressing intensity (PPDA, inverted)", False),
        ("high_press_share", "Pressures in opponent half %", True),
        ("defensive_line_height", "Defensive action height", True),
    ],
    "Chances": [
        ("xg", "xG for", True),
        ("xg_against", "xG against (inverted)", False),
        ("box_shots", "Shots from inside the box", True),
        ("counter_shots", "Counter-attack shots", True),
    ],
}
FLAT = [m for group in METRICS.values() for m in group]


@st.cache_data(show_spinner=False)
def _team_table(dataset):
    ts = da.csv("team_match_stats.csv")
    agg = ts.groupby("team").agg(matches=("match_id", "nunique"), points=("points", "sum"),
                                 **{c: (c, "mean") for c, _, _ in FLAT})
    pct = pd.DataFrame(index=agg.index)
    for c, _, up in FLAT:
        r = agg[c].rank(pct=True, method="average")
        pct[c] = r if up else 1 - r + 1 / len(agg)
    return agg, pct


def _rolling_xgd(ts, team, win):
    d = ts[ts["team"] == team].sort_values("match_date")
    return d, (d["xg"] - d["xg_against"]).rolling(win, min_periods=1).mean()


def render(ctx):
    agg, pct = _team_table(da.DATASET)
    ui.page_header("Team style", "How does a team play — possession, pressing, width, chance quality — compared "
                   "with a rival and with everyone else in the dataset?", ui.context(ctx), ("desc", "sb"))
    teams = da.teams()
    a = ui.focus_team(ctx)
    by_points = agg.sort_values("points", ascending=False).index.tolist()
    b_opts = [t for t in teams if t != a]
    default_b = next((t for t in by_points if t != a), b_opts[0])
    with ui.toolbar("ts"):
        c1, c2 = st.columns([1.2, 2])
        b = c1.selectbox("Compare with", b_opts, index=b_opts.index(default_b), key=f"ts_b_{a}",
                         help="Default: the team with the most points (other than the focus team).")
        c2.markdown(f'<p class="ss-side-label">Reading the page</p>Percentiles rank per-match averages among all '
                    f'{len(agg)} teams; 100 = most. Change the focus team in the sidebar.', unsafe_allow_html=True)
    sa, sb = da.short(a), da.short(b)

    if not da.is_full_season():
        other = b if b != da.PRIMARY_TEAM else a
        ui.limitation(f"Single-team dataset: {da.PRIMARY_TEAM} has {agg.loc[da.PRIMARY_TEAM, 'matches']} matches, "
                      f"but {other} only {agg.loc[other, 'matches']} — all against {da.PRIMARY_TEAM}. Opponent styles "
                      "are heavily shaped by that one opponent.")

    gaps = sorted(FLAT, key=lambda m: -abs(pct.loc[a, m[0]] - pct.loc[b, m[0]]))[:3]
    ui.takeaways([(lab, f"{ui.esc(sa)} {ui.ordinal(round(pct.loc[a, c] * 100))} vs {ui.esc(sb)} "
                        f"{ui.ordinal(round(pct.loc[b, c] * 100))} pct",
                   f"Per match: {agg.loc[a, c]:.2f} vs {agg.loc[b, c]:.2f}")
                  for c, lab, _ in gaps], title=f"Biggest style differences · {sa} vs {sb}")

    ts = da.csv("team_match_stats.csv")
    win = 5 if da.is_full_season() else 3
    _, ra = _rolling_xgd(ts, a, win)
    _, rb = _rolling_xgd(ts, b, win)
    ppm = {t: agg.loc[t, "points"] / agg.loc[t, "matches"] for t in (a, b)}
    xgd = {t: agg.loc[t, "xg"] - agg.loc[t, "xg_against"] for t in (a, b)}
    ui.kpis([
        dict(label=f"{sa} · points / match", value=f"{ppm[a]:.2f}", delta=f"{ppm[a] - ppm[b]:+.2f} vs {sb}",
             help=f"{a}: {agg.loc[a, 'matches']} matches"),
        dict(label=f"{sa} · xG diff / match", value=f"{xgd[a]:+.2f}", delta=f"{xgd[a] - xgd[b]:+.2f} vs {sb}",
             chart_data=ra.round(3).tolist(), chart_type="area",
             help=f"StatsBomb xG for minus xG against, per match; sparkline = {win}-match rolling value"),
        dict(label=f"{sb} · points / match", value=f"{ppm[b]:.2f}", help=f"{b}: {agg.loc[b, 'matches']} matches"),
        dict(label=f"{sb} · xG diff / match", value=f"{xgd[b]:+.2f}", chart_data=rb.round(3).tolist(),
             chart_type="area", help=f"StatsBomb xG for minus xG against, per match; sparkline = {win}-match rolling"),
    ])

    higher = sum(pct.loc[a, c] > pct.loc[b, c] for c, _, _ in FLAT)
    with ui.panel(f"{ui.esc(sa)} rank higher than {ui.esc(sb)} on {higher} of {len(FLAT)} style measures",
                  "Percentile among all teams (100 = most). 'Inverted' rows are flipped so right always means more "
                  "pressing / fewer chances conceded. Hover for raw per-match values.", key="ts_fp"):
        fig = go.Figure()
        labels, ya, yb, raw_a, raw_b = [], [], [], [], []
        for group, items in METRICS.items():
            for c, label, _ in items:
                labels.append(label)
                ya.append(pct.loc[a, c] * 100)
                yb.append(pct.loc[b, c] * 100)
                raw_a.append(agg.loc[a, c])
                raw_b.append(agg.loc[b, c])
        for i, lab in enumerate(labels):
            fig.add_shape(type="line", x0=min(ya[i], yb[i]), x1=max(ya[i], yb[i]), y0=lab, y1=lab,
                          line=dict(color=MUTED, width=2), layer="below")
        for name, xs, raw, color, sym in [(a, ya, raw_a, BLUE, "circle"), (b, yb, raw_b, ORANGE, "diamond")]:
            fig.add_trace(go.Scatter(x=xs, y=labels, mode="markers", name=name, customdata=raw,
                                     marker=dict(size=12, color=color, symbol=sym, line=dict(color=SURFACE, width=2)),
                                     hovertemplate=f"<b>{name}</b><br>%{{y}}<br>%{{customdata:.2f}} per match · "
                                                   f"%{{x:.0f}}th percentile<extra></extra>"))
        fig.add_vline(x=50, line_color=GRID, line_width=1)
        fig.update_layout(xaxis=dict(range=[0, 102], title="percentile among teams (100 = most)"),
                          yaxis=dict(autorange="reversed", categoryorder="array", categoryarray=labels))
        st.plotly_chart(style_figure(fig, 500))

    n = len(agg)
    rank_poss = int(agg["pass_share"].rank(ascending=False, method="min")[a])
    rank_press = int(agg["ppda"].rank(ascending=True, method="min")[a])
    l, r = st.columns(2)
    with l:
        with ui.panel(f"{ui.esc(sa)}: {ui.ordinal(rank_poss)} for possession, {ui.ordinal(rank_press)} for pressing "
                      f"of {n}", "PPDA = opponent passes allowed per defensive action in the opponent's 60 % of the "
                      "pitch; axis reversed so more intense pressing is to the right.", key="ts_map"):
            fig = go.Figure()
            rest = agg.drop(index=[a, b])
            fig.add_trace(go.Scatter(x=rest["ppda"], y=rest["pass_share"], mode="markers+text", name="Other teams",
                                     text=[da.short(t) for t in rest.index], textposition="top center",
                                     textfont=dict(size=10, color=INK2), marker=dict(size=9, color=MUTED),
                                     customdata=rest.index, hovertemplate="%{customdata}<br>PPDA %{x:.1f}<br>"
                                                                           "pass share %{y:.1f}%<extra></extra>"))
            for t, color, sym in [(a, BLUE, "circle"), (b, ORANGE, "diamond")]:
                fig.add_trace(go.Scatter(x=[agg.loc[t, "ppda"]], y=[agg.loc[t, "pass_share"]], mode="markers+text",
                                         name=t, text=[da.short(t)], textposition="top center",
                                         textfont=dict(color=INK, size=12),
                                         marker=dict(size=15, color=color, symbol=sym, line=dict(color=SURFACE, width=2)),
                                         hovertemplate=f"{t}<br>PPDA %{{x:.1f}}<br>pass share %{{y:.1f}}%<extra></extra>"))
            fig.update_layout(xaxis=dict(title="PPDA (← less pressing · more pressing →)", autorange="reversed"),
                              yaxis_title="Pass share %", showlegend=False)
            st.plotly_chart(style_figure(fig, 420))
    with r:
        with ui.panel(f"Latest {win}-match xG difference: {ui.esc(sa)} {ra.iloc[-1]:+.2f}, {ui.esc(sb)} "
                      f"{rb.iloc[-1]:+.2f}", f"Rolling {win}-match mean of xG for − xG against; above 0 = created "
                      "better chances than conceded.", key="ts_form"):
            fig = go.Figure()
            for t, color in [(a, BLUE), (b, ORANGE)]:
                d, roll = _rolling_xgd(ts, t, win)
                fig.add_trace(go.Scatter(x=d["match_date"], y=roll, mode="lines", name=t,
                                         line=dict(color=color, width=2), customdata=d["opponent"],
                                         hovertemplate=f"{t}<br>%{{x}} vs %{{customdata}}<br>{win}-match xG diff "
                                                       f"%{{y:+.2f}}<extra></extra>"))
            fig.add_hline(y=0, line_color=GRID, line_width=1)
            fig.update_layout(yaxis_title=f"{win}-match rolling xG for − against")
            st.plotly_chart(style_figure(fig, 420))

    with ui.details("All metrics (per-match averages)"):
        tbl = pd.DataFrame({"Metric": [lab for _, lab, _ in FLAT],
                            a: [agg.loc[a, c] for c, _, _ in FLAT], b: [agg.loc[b, c] for c, _, _ in FLAT],
                            "Dataset average": [agg[c].mean() for c, _, _ in FLAT]})
        st.dataframe(tbl, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                          for c in (a, b, "Dataset average")})
    ui.limitation("Style metrics are descriptive averages over the season; they mix home and away matches and "
                  "game states (a team that leads early will press and pass differently).")
