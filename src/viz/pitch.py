"""
Interactive Plotly helpers: palette, chart styling and football pitches
(StatsBomb 120 x 80 yard frame, team attacking left -> right, low y = left
touchline drawn at the TOP so the picture matches the usual broadcast view).

Palette (redesign 2026-12-06): the eight categorical hues are the dark-mode
steps of a validated colour-blind-safe palette, used in this fixed order and
never cycled (checked with the dataviz validator against the app surface:
lightness band, chroma, adjacent CVD separation >= 10 dE, contrast >= 3:1).
Magnitudes use one blue ramp; signed values a blue <-> red diverging ramp
with a grey midpoint. Text always uses the ink colours, never a series colour.
"""

import math

import numpy as np
import plotly.graph_objects as go

# ---- categorical slots (fixed order) ----
SERIES = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = SERIES

# ---- chrome / ink ----
SURFACE = "#161b22"            # chart cards (app background #0e1117)
INK = "#e6e9ee"
INK2 = "#98a2b0"
GRID = "#232a33"
AXIS = "#3a4350"
MUTED = "#566070"          # de-emphasised marks (the "rest" when one entity is highlighted)
FONT = "'Segoe UI Variable Text', 'Segoe UI', system-ui, -apple-system, Arial, sans-serif"

# ---- status (reserved: good / warning / critical, always with icon + label) ----
STATUS_GOOD, STATUS_WARN, STATUS_CRIT = "#0aac23", "#fbb315", "#dc3c3d"

# ---- ramps ----
SEQ = [[0.0, "#16263b"], [0.2, "#0f4a96"], [0.45, "#1b64be"], [0.7, "#338ced"], [0.88, "#84b9f3"], [1.0, "#cce3fd"]]
DIVERGING = [[0.0, "#eb6263"], [0.5, "#3a414c"], [1.0, "#338ced"]]

# legacy names used by older code
ACCENT, GOLD = BLUE, ORANGE

PITCH_BG = "#13211a"
LINE = "rgba(220, 235, 225, 0.45)"


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


def style_figure(fig, height=None, legend_top=True):
    """Recessive hairline grid, transparent surfaces, ink text, horizontal legend above the plot."""
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK, size=13), margin=dict(l=18, r=20, t=52, b=14),
        title=dict(x=0.0, xanchor="left", xref="container", pad=dict(l=16), font=dict(size=15, color=INK)),
        legend=dict(bgcolor="rgba(0,0,0,0)", font=dict(color=INK2),
                    **(dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1) if legend_top else {})),
        hoverlabel=dict(bgcolor="#1c222b", bordercolor=AXIS, font=dict(family=FONT, color=INK)),
        colorway=SERIES,
    )
    axis = dict(gridcolor=GRID, zerolinecolor=AXIS, linecolor=AXIS, tickfont=dict(color=INK2),
                title_font=dict(color=INK2))
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis)
    titled, top_legend = bool(fig.layout.title.text), legend_top and _legend_shown(fig)
    if titled and top_legend:
        # Title and legend on separate rows, so a long title never runs under the legend.
        fig.update_layout(margin_t=84, title=dict(y=1, yref="container", yanchor="top", pad=dict(t=16, l=16)))
    elif not titled:
        # Untitled charts sit in a dashboard panel whose header carries the title.
        polar = any(getattr(t, "type", "") == "scatterpolar" for t in fig.data)
        fig.update_layout(margin=dict(l=64 if polar else 6, r=64 if polar else 12, t=40 if top_legend else 10,
                                      b=28 if polar else 6))
    if height:
        fig.update_layout(height=height)
    return fig


def _legend_shown(fig):
    if fig.layout.showlegend is not None:
        return bool(fig.layout.showlegend)
    shown = [t for t in fig.data if t.showlegend is not False]
    return len(shown) >= 2 or any(t.showlegend is True for t in shown)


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
        s.update(line=dict(color=LINE, width=1.2), layer="below")
        fig.add_shape(**s)

    for cx, a0, a1, show in [(108, math.radians(127), math.radians(233), True),
                             (12, math.radians(-53), math.radians(53), not half)]:
        if show:
            ax, ay = _arc(cx, 40, 10, a0, a1)
            fig.add_trace(go.Scatter(x=ax, y=ay, mode="lines", line=dict(color=LINE, width=1.2),
                                     hoverinfo="skip", showlegend=False))
    spots = [(108, 40)] + ([] if half else [(12, 40), (60, 40)])
    fig.add_trace(go.Scatter(x=[s[0] for s in spots], y=[s[1] for s in spots], mode="markers",
                             marker=dict(color=LINE, size=4), hoverinfo="skip", showlegend=False))

    fig.update_xaxes(range=[x0 - 3, 123], visible=False, fixedrange=True)
    fig.update_yaxes(range=[82, -2], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1)
    fig.update_layout(
        height=height, plot_bgcolor=PITCH_BG, paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=44 if title else 8, b=8), font=dict(family=FONT, color=INK),
        title=dict(text=title, x=0.01, font=dict(size=14, color=INK)) if title else None,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="#1c222b", bordercolor=AXIS, font=dict(family=FONT, color=INK)),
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
        color = rgba("#cfe3f7", 0.10 if dim else 0.18 + 0.6 * r.total / max_w)
        hover = f"{r.player_a} ↔ {r.player_b}<br>{r.total} completed passes ({r.strength})"
        if edge_extra and (r.player_a, r.player_b) in edge_extra:
            hover += "<br>" + edge_extra[(r.player_a, r.player_b)]
        fig.add_trace(go.Scatter(
            x=[a["avg_x"], b["avg_x"]], y=[a["avg_y"], b["avg_y"]], mode="lines",
            line=dict(color=color, width=1 + 8 * r.total / max_w), hoverinfo="text", text=hover,
            showlegend=False))
    size = 14 + 30 * nodes["weighted_degree"] / max(1, nodes["weighted_degree"].max())
    fig.add_trace(go.Scatter(
        x=nodes["avg_x"], y=nodes["avg_y"], mode="markers+text",
        text=nodes["short_name"], textposition="bottom center", textfont=dict(size=11, color=INK),
        marker=dict(size=size, color=nodes[node_color], colorscale=SEQ, showscale=True,
                    line=dict(color=[ORANGE if p == highlight else PITCH_BG for p in nodes["player"]],
                              width=[4 if p == highlight else 2 for p in nodes["player"]]),
                    colorbar=dict(title=dict(text=node_color.replace("_", " "), side="right", font=dict(color=INK2)),
                                  thickness=10, len=0.6, tickfont=dict(color=INK2))),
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
        sh.update(line=dict(color=LINE, width=1.2), layer="below")
        fig.add_shape(**sh)
    ax, ay = _arc(40, 108, 10, math.radians(-127), math.radians(-53))
    cx, cy = _arc(40, 60, 10, 0, math.pi)
    for xs, ys in [(ax, ay), (cx, cy)]:
        fig.add_trace(go.Scatter(x=xs, y=ys, mode="lines", line=dict(color=LINE, width=1.2),
                                 hoverinfo="skip", showlegend=False))
    fig.add_trace(go.Scatter(x=[40], y=[108], mode="markers", marker=dict(color=LINE, size=4),
                             hoverinfo="skip", showlegend=False))
    # constrain="domain": keep the pitch's ranges and shrink the drawing area to the 1:1 aspect. With the default
    # ("range") Plotly widened both ranges when the chart first rendered in a narrow container (2026-12-15), which
    # drew the half pitch at a third of its size.
    fig.update_xaxes(range=[-2, 82], visible=False, fixedrange=True, constrain="domain")
    fig.update_yaxes(range=[58, 123], visible=False, fixedrange=True, scaleanchor="x", scaleratio=1,
                     constrain="domain")
    fig.update_layout(
        height=height, plot_bgcolor=PITCH_BG, paper_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=44 if title else 8, b=8), font=dict(family=FONT, color=INK),
        title=dict(text=title, x=0.01, font=dict(size=14, color=INK)) if title else None,
        legend=dict(orientation="h", yanchor="top", y=-0.01, xanchor="center", x=0.5, bgcolor="rgba(0,0,0,0)",
                    font=dict(color=INK2)),
        hoverlabel=dict(bgcolor="#1c222b", bordercolor=AXIS, font=dict(family=FONT, color=INK)))
    return fig


def shot_map_figure(shots, xg_col="xg_mlp", title=None, height=560, selected=None):
    fig = vertical_half_pitch(height=height, title=title)
    for is_goal, name, color, symbol in [(0, "No goal", BLUE, "circle"), (1, "Goal", ORANGE, "star")]:
        s = shots[shots["goal"] == is_goal]
        if s.empty:
            continue
        fig.add_trace(go.Scatter(
            x=s["y"], y=s["x"], mode="markers", name=name,
            marker=dict(size=7 + 38 * np.sqrt(s[xg_col].clip(0, 1)), color=color, symbol=symbol,
                        opacity=0.8, line=dict(color=PITCH_BG, width=2)),
            customdata=np.stack([s["player"], s["minute"], s[xg_col], s["statsbomb_xg"],
                                 s["body_part"], s["shot_type"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> %{customdata[1]}'<br>xG (size) %{customdata[2]:.3f}"
                          "<br>StatsBomb xG %{customdata[3]:.3f}<br>%{customdata[4]} · %{customdata[5]}<extra></extra>"))
    if selected is not None:
        fig.add_trace(go.Scatter(x=[selected["y"]], y=[selected["x"]], mode="markers", name="Selected",
                                 marker=dict(size=30, color="rgba(0,0,0,0)", line=dict(color=INK, width=3)),
                                 hoverinfo="skip"))
    return fig


def freeze_frame_figure(shot, frame, height=430):
    fig = vertical_half_pitch(height=height, title="Freeze frame at the moment of the shot")
    fig.add_trace(go.Scatter(x=[shot["y"], 36, 44, shot["y"]], y=[shot["x"], 120, 120, shot["x"]],
                             fill="toself", fillcolor="rgba(236,236,236,0.10)", line=dict(color="rgba(236,236,236,0.35)"),
                             hoverinfo="skip", name="Shooting cone"))
    groups = [
        (frame[frame["teammate"] == 1], "Team-mate", BLUE, "circle"),
        (frame[(frame["teammate"] == 0) & (frame["keeper"] == 0)], "Defender", ORANGE, "square"),
        (frame[(frame["teammate"] == 0) & (frame["keeper"] == 1)], "Goalkeeper", AQUA, "diamond"),
    ]
    for df, name, color, symbol in groups:
        if len(df):
            fig.add_trace(go.Scatter(x=df["y"], y=df["x"], mode="markers", name=name,
                                     marker=dict(size=11, color=color, symbol=symbol, line=dict(color=PITCH_BG, width=2)),
                                     text=df["player"], hovertemplate="%{text}<extra>" + name + "</extra>"))
    fig.add_trace(go.Scatter(x=[shot["y"]], y=[shot["x"]], mode="markers", name="Shooter",
                             marker=dict(size=17, color=INK, symbol="star", line=dict(color=PITCH_BG, width=2)),
                             text=[shot["player"]], hovertemplate="%{text}<extra>Shooter</extra>"))
    return fig


def formation_figure(xi, title=None, height=520):
    fig = pitch_figure(height=height, title=title)
    fit = np.array([r["fit"] for r in xi])
    fig.add_trace(go.Scatter(
        x=[r["x"] for r in xi], y=[r["y"] for r in xi], mode="markers+text",
        text=[f"{r['slot']}<br>{r['player'].split()[-1]}" for r in xi], textposition="bottom center",
        textfont=dict(size=11, color=INK),
        marker=dict(size=30, color=fit, cmin=0.4, cmax=1.0, colorscale=SEQ,
                    line=dict(color=PITCH_BG, width=2), showscale=True,
                    colorbar=dict(title=dict(text="role fit", side="right", font=dict(color=INK2)), thickness=10,
                                  len=0.6, tickfont=dict(color=INK2))),
        customdata=np.stack([[r["player"] for r in xi], fit,
                             [r["natural_position"] or "-" for r in xi],
                             [r["minutes_in_position"] for r in xi]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>fit %{customdata[1]:.2f}<br>"
                      "usual position: %{customdata[2]} (%{customdata[3]:.0f} min)<extra></extra>",
        showlegend=False))
    return fig
