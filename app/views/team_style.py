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


def render(ctx):
    agg, pct = _team_table(da.DATASET)
    ui.header("Team style comparison", "How two teams play, measured from every on-ball event: possession, "
              "pressing, width and chance quality, ranked against the rest of the dataset.",
              eyebrow=da.SHORT_LABEL.get(da.DATASET, da.DATASET))
    ui.tags("desc", "sb")
    teams = da.teams()
    by_points = agg.sort_values("points", ascending=False).index.tolist()
    c1, c2 = st.columns(2)
    a = c1.selectbox("Team A", teams, key="ts_a")
    b_opts = [t for t in teams if t != a]
    default_b = next((t for t in by_points if t != a), b_opts[0])
    b = c2.selectbox("Team B", b_opts, index=b_opts.index(default_b), key=f"ts_b_{a}")

    if not da.is_full_season():
        ui.limitation(f"Single-team dataset: {da.PRIMARY_TEAM} has {agg.loc[da.PRIMARY_TEAM, 'matches']} matches, "
                      f"but {b if b != da.PRIMARY_TEAM else a} only {agg.loc[b if b != da.PRIMARY_TEAM else a, 'matches']} "
                      f"— all against {da.PRIMARY_TEAM}. Opponent styles are heavily shaped by that one opponent.")

    k = st.columns(4)
    for i, t in enumerate((a, b)):
        k[2 * i].metric(f"{da.short(t)} · points / match", f"{agg.loc[t, 'points'] / agg.loc[t, 'matches']:.2f}",
                        help=f"{t}: {agg.loc[t, 'matches']} matches")
        k[2 * i + 1].metric(f"{da.short(t)} · xG diff / match", f"{agg.loc[t, 'xg'] - agg.loc[t, 'xg_against']:+.2f}",
                            help=f"{t}: StatsBomb xG for minus xG against, per match")

    st.markdown("#### Style fingerprint (percentile among all teams)")
    fig = go.Figure()
    labels, ya, yb, ra, rb = [], [], [], [], []
    for group, items in METRICS.items():
        for c, label, _ in items:
            labels.append(f"{label}")
            ya.append(pct.loc[a, c] * 100)
            yb.append(pct.loc[b, c] * 100)
            ra.append(agg.loc[a, c])
            rb.append(agg.loc[b, c])
    for i, lab in enumerate(labels):
        fig.add_shape(type="line", x0=min(ya[i], yb[i]), x1=max(ya[i], yb[i]), y0=lab, y1=lab,
                      line=dict(color=MUTED, width=2), layer="below")
    for name, xs, raw, color, sym in [(a, ya, ra, BLUE, "circle"), (b, yb, rb, ORANGE, "diamond")]:
        fig.add_trace(go.Scatter(x=xs, y=labels, mode="markers", name=name, customdata=raw,
                                 marker=dict(size=12, color=color, symbol=sym, line=dict(color=SURFACE, width=2)),
                                 hovertemplate=f"<b>{name}</b><br>%{{y}}<br>%{{customdata:.2f}} per match · "
                                               f"%{{x:.0f}}th percentile<extra></extra>"))
    fig.add_vline(x=50, line_color=GRID, line_width=1)
    fig.update_layout(xaxis=dict(range=[0, 102], title="percentile among teams (100 = most)"),
                      yaxis=dict(autorange="reversed", categoryorder="array", categoryarray=labels))
    st.plotly_chart(style_figure(fig, 520))
    st.caption("Per-match averages ranked among the dataset's teams. 'Inverted' rows are flipped so that right "
               "always means more pressing / fewer chances conceded. Hover for raw values.")

    l, r = st.columns(2)
    with l:
        st.markdown("#### Style map")
        fig = go.Figure()
        rest = agg.drop(index=[a, b])
        fig.add_trace(go.Scatter(x=rest["ppda"], y=rest["pass_share"], mode="markers+text", name="Other teams",
                                 text=[da.short(t) for t in rest.index], textposition="top center",
                                 textfont=dict(size=10, color=INK2), marker=dict(size=9, color=MUTED),
                                 customdata=rest.index, hovertemplate="%{customdata}<br>PPDA %{x:.1f}<br>"
                                                                       "pass share %{y:.1f}%<extra></extra>"))
        for t, color, sym in [(a, BLUE, "circle"), (b, ORANGE, "diamond")]:
            fig.add_trace(go.Scatter(x=[agg.loc[t, "ppda"]], y=[agg.loc[t, "pass_share"]], mode="markers+text",
                                     name=t, text=[t], textposition="top center", textfont=dict(color=INK, size=12),
                                     marker=dict(size=15, color=color, symbol=sym, line=dict(color=SURFACE, width=2)),
                                     hovertemplate=f"{t}<br>PPDA %{{x:.1f}}<br>pass share %{{y:.1f}}%<extra></extra>"))
        fig.update_layout(xaxis=dict(title="PPDA (← more pressing)", autorange="reversed"),
                          yaxis_title="Pass share %", showlegend=False)
        st.plotly_chart(style_figure(fig, 440))
        st.caption("PPDA = opponent passes allowed per defensive action in the opponent's 60 % of the pitch; the "
                   "axis is reversed so more intense pressing is to the right.")
    with r:
        st.markdown("#### Form: rolling xG difference")
        ts = da.csv("team_match_stats.csv")
        fig = go.Figure()
        win = 5 if da.is_full_season() else 3
        for t, color in [(a, BLUE), (b, ORANGE)]:
            d = ts[ts["team"] == t].sort_values("match_date")
            roll = (d["xg"] - d["xg_against"]).rolling(win, min_periods=1).mean()
            fig.add_trace(go.Scatter(x=d["match_date"], y=roll, mode="lines", name=t, line=dict(color=color, width=2),
                                     customdata=d["opponent"],
                                     hovertemplate=f"{t}<br>%{{x}} vs %{{customdata}}<br>{win}-match xG diff "
                                                   f"%{{y:+.2f}}<extra></extra>"))
        fig.add_hline(y=0, line_color=GRID, line_width=1)
        fig.update_layout(yaxis_title=f"{win}-match rolling xG for − against")
        st.plotly_chart(style_figure(fig, 440))

    with st.expander("All metrics (per-match averages)", expanded=False):
        tbl = pd.DataFrame({"Metric": [lab for _, lab, _ in FLAT],
                            a: [agg.loc[a, c] for c, _, _ in FLAT], b: [agg.loc[b, c] for c, _, _ in FLAT],
                            "Dataset average": [agg[c].mean() for c, _, _ in FLAT]})
        st.dataframe(tbl, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                          for c in (a, b, "Dataset average")})
    ui.limitation("Style metrics are descriptive averages over the season; they mix home and away matches and "
                  "game states (a team that leads early will press and pass differently).")
