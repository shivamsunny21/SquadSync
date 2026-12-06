"""
Interactive Plotly football-pitch helpers (StatsBomb 120 x 80 yard frame,
team attacking left -> right, low y = left touchline drawn at the TOP so
that the picture matches the usual broadcast view of a team attacking right).
"""

import math

import numpy as np
import plotly.graph_objects as go

PITCH_BG = "#0f2a1f"
LINE = "rgba(220, 235, 225, 0.55)"
ACCENT = "#3ddc97"
GOLD = "#f5c542"
RED = "#ff6b6b"
BLUE = "#5aa9ff"
MUTED = "#8b98a5"
FONT = "Inter, Segoe UI, system-ui, sans-serif"


def _arc(cx, cy, r, a0, a1, n=40):
    t = np.linspace(a0, a1, n)
    return cx + r * np.cos(t), cy + r * np.sin(t)


def pitch_figure(half=False, height=520, title=None):
    fig = go.Figure()
    x0 = 60 if half else 0
    shapes = [
        dict(type="rect", x0=x0, y0=0, x1=120, y1=80),
        dict(type="rect", x0=102, y0=18, x1=120, y1=62),
        dict(type="rect", x0=114, y0=30, x1=120, y1=50),
        dict(type="rect", x0=120, y0=36, x1=121.5, y1=44),
    ]
    if not half:
        shapes += [
            dict(type="line", x0=60, y0=0, x1=60, y1=80),
            dict(type="circle", x0=50, y0=30, x1=70, y1=50),
            dict(type="rect", x0=0, y0=18, x1=18, y1=62),
            dict(type="rect", x0=0, y0=30, x1=6, y1=50),
            dict(type="rect", x0=-1.5, y0=36, x1=0, y1=44),
        ]
    else:
        shapes.append(dict(type="line", x0=60, y0=0, x1=60, y1=80))
    for s in shapes:
        s.update(line=dict(color=LINE, width=1.5), layer="below")
        fig.add_shape(**s)

    # penalty arcs and spots
    for cx, a0, a1, show in [(108, math.radians(127), math.radians(233), True),
                             (12, math.radians(-53), math.radians(53), not half)]:
        if show:
            ax, ay = _arc(cx, 40, 10, a0, a1)
            fig.add_trace(go.Scatter(x=ax, y=ay, mode="lines", line=dict(color=LINE, width=1.5),
                                     hoverinfo="skip", showlegend=False))
    spots = [(108, 40)] + ([] if half else [(12, 40), (60, 40)])
    fig.add_trace(go.Scatter(x=[s[0] for s in spots], y=[s[1] for s in spots], mode="markers",
                             marker=dict(color=LINE, size=4), hoverinfo="skip", showlegend=False))

    fig.update_xaxes(range=[x0 - 3, 123], visible=False, fixedrange=True)
    fig.update_yaxes(range=[82, -2], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        height=height, plot_bgcolor=PITCH_BG, paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40 if title else 8, b=8), font=dict(family=FONT, color="#e6edf3"),
        title=dict(text=title, x=0.01, font=dict(size=15)) if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(font=dict(family=FONT)),
    )
    return fig


def passing_network_figure(nodes, links, min_passes=3, node_color="betweenness_weighted",
                           highlight=None, title=None, height=540, edge_extra=None):
    """
    nodes: DataFrame(player, short_name, avg_x, avg_y, weighted_degree, <node_color>)
    links: DataFrame(player_a, player_b, total, strength) - undirected link totals
    edge_extra: optional dict {(a, b): text} appended to the hover of each link
    """
    fig = pitch_figure(height=height, title=title)
    pos = nodes.set_index("player")
    shown = links[links["total"] >= min_passes]
    max_w = max(1, shown["total"].max()) if len(shown) else 1
    for r in shown.itertuples():
        if r.player_a not in pos.index or r.player_b not in pos.index:
            continue
        a, b = pos.loc[r.player_a], pos.loc[r.player_b]
        dim = highlight is not None and highlight not in (r.player_a, r.player_b)
        color = "rgba(61,220,151,{})".format(0.15 if dim else 0.25 + 0.6 * r.total / max_w)
        hover = f"{r.player_a} ↔ {r.player_b}<br>{r.total} completed passes ({r.strength})"
        if edge_extra and (r.player_a, r.player_b) in edge_extra:
            hover += "<br>" + edge_extra[(r.player_a, r.player_b)]
        fig.add_trace(go.Scatter(
            x=[a["avg_x"], b["avg_x"]], y=[a["avg_y"], b["avg_y"]], mode="lines",
            line=dict(color=color, width=1 + 9 * r.total / max_w), hoverinfo="text", text=hover,
            showlegend=False))
    size = 14 + 34 * nodes["weighted_degree"] / max(1, nodes["weighted_degree"].max())
    line_w = [4 if p == highlight else 1 for p in nodes["player"]]
    fig.add_trace(go.Scatter(
        x=nodes["avg_x"], y=nodes["avg_y"], mode="markers+text",
        text=nodes["short_name"], textposition="bottom center",
        textfont=dict(size=11, color="#ffffff"),
        marker=dict(size=size, color=nodes[node_color], colorscale="Viridis", showscale=True,
                    line=dict(color=[GOLD if p == highlight else "#0b1310" for p in nodes["player"]], width=line_w),
                    colorbar=dict(title=dict(text=node_color.replace("_", " "), side="right"), thickness=10, len=0.6)),
        customdata=np.stack([nodes["player"], nodes["weighted_degree"], nodes[node_color]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>weighted degree %{customdata[1]}<br>"
                      + node_color.replace("_", " ") + " %{customdata[2]:.3f}<extra></extra>",
        showlegend=False))
    return fig


def vertical_half_pitch(height=520, title=None):
    """Attacking half drawn vertically (goal at the top). Plot coords: X = pitch y, Y = pitch x."""
    fig = go.Figure()
    shapes = [dict(type="rect", x0=0, y0=60, x1=80, y1=120), dict(type="rect", x0=18, y0=102, x1=62, y1=120),
              dict(type="rect", x0=30, y0=114, x1=50, y1=120), dict(type="rect", x0=36, y0=120, x1=44, y1=121.5)]
    for sh in shapes:
        sh.update(line=dict(color=LINE, width=1.5), layer="below")
        fig.add_shape(**sh)
    ax, ay = _arc(40, 108, 10, math.radians(-127), math.radians(-53))
    cx, cy = _arc(40, 60, 10, 0, math.pi)
    for xs, ys in [(ax, ay), (cx, cy)]:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=LINE, width=1.5),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[40], y=[108], mode="markers", marker=dict(color=LINE, size=4),
                             hoverinfo="skip", showlegend=False))
    fig.update_xaxes(range=[-2, 82], visible=False, fixedrange=True)
    fig.update_yaxes(range=[58, 123], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        height=height, plot_bgcolor=PITCH_BG, paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=40 if title else 8, b=8), font=dict(family=FONT, color="#e6edf3"),
        title=dict(text=title, x=0.01, font=dict(size=15)) if title else None,
        legend=dict(orientation="h", yanchor="top", y=-0.01, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)"))
    return fig


def shot_map_figure(shots, xg_col="xg_mlp", title=None, height=560, selected=None):
    fig = vertical_half_pitch(height=height, title=title)
    for is_goal, name, color, symbol in [(0, "No goal", BLUE, "circle"), (1, "Goal", GOLD, "star")]:
        s = shots[shots["goal"] == is_goal]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s["y"], y=s["x"], mode="markers", name=name,
            marker=dict(size=7 + 38 * np.sqrt(s[xg_col].clip(0, 1)), color=color, symbol=symbol,
                        opacity=0.75, line=dict(color="#0b1310", width=1)),
            customdata=np.stack([s["player"], s["minute"], s[xg_col], s["statsbomb_xg"],
                                 s["body_part"], s["shot_type"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}'<br>xG (size) %{customdata[2]:.3f}"
                          "<br>StatsBomb xG %{customdata[3]:.3f}<br>%{customdata[4]} · %{customdata[5]}<extra></extra>"))
    if selected is not None:
        fig.add_trace(go.Scatter(x=[selected["y"]], y=[selected["x"]], mode="markers", name="Selected",
                                 marker=dict(size=30, color="rgba(0,0,0,0)", line=dict(color=RED, width=3)),
                                 hoverinfo="skip"))
    return fig


def freeze_frame_figure(shot, frame, height=430):
    fig = vertical_half_pitch(height=height, title="Freeze frame at the moment of the shot")
    fig.add_trace(go.Scatter(x=[shot["y"], 36, 44, shot["y"]], y=[shot["x"], 120, 120, shot["x"]],
                             fill="toself", fillcolor="rgba(245,197,66,0.15)", line=dict(color="rgba(245,197,66,0.5)"),
                             hoverinfo="skip", name="Shooting cone"))
    groups = [
        (frame[(frame["teammate"] == 0) & (frame["keeper"] == 0)], "Defender", RED, "circle"),
        (frame[(frame["teammate"] == 0) & (frame["keeper"] == 1)], "Goalkeeper", "#c084fc", "diamond"),
        (frame[frame["teammate"] == 1], "Team-mate", BLUE, "circle"),
    ]
    for df, name, color, symbol in groups:
        if len(df):
            fig.add_trace(go.Scatter(x=df["y"], y=df["x"], mode="markers", name=name,
                                     marker=dict(size=11, color=color, symbol=symbol, line=dict(color="#0b1310", width=1)),
                                     text=df["player"], hovertemplate="%{text}<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=[shot["y"]], y=[shot["x"]], mode="markers", name="Shooter",
                             marker=dict(size=16, color=GOLD, symbol="star", line=dict(color="#0b1310", width=1)),
                             text=[shot["player"]], hovertemplate="%{text}<extra>Shooter</extra>"))
    return fig


def formation_figure(xi, title=None, height=520):
    fig = pitch_figure(height=height, title=title)
    fit = np.array([r["fit"] for r in xi])
    fig.add_trace(go.Scatter(
        x=[r["x"] for r in xi], y=[r["y"] for r in xi], mode="markers+text",
        text=[f"{r['slot']}<br>{r['player'].split()[-1]}" for r in xi], textposition="bottom center",
        textfont=dict(size=11, color="#ffffff"),
        marker=dict(size=30, color=fit, cmin=0.4, cmax=1.0, colorscale=[[0, RED], [0.5, GOLD], [1, ACCENT]],
                    line=dict(color="#0b1310", width=2), showscale=True,
                    colorbar=dict(title=dict(text="role fit", side="right"), thickness=10, len=0.6)),
        customdata=np.stack([[r["player"] for r in xi], fit,
                             [r["natural_position"] or "-" for r in xi],
                             [r["minutes_in_position"] for r in xi]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>fit %{customdata[1]:.2f}<br>"
                      "usual position: %{customdata[2]} (%{customdata[3]:.0f} min)<extra></extra>",
        showlegend=False))
    return fig


def style_figure(fig, height=None):
    fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family=FONT, color="#e6edf3"), margin=dict(l=10, r=10, t=40, b=10),
                      legend=dict(bgcolor="rgba(0,0,0,0)"))
    if height:
        fig.update_layout(height=height)
    return fig
