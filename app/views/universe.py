"""Player universe: every fingerprint of four leagues on one map, coloured by role, league or threat."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import INK, INK2, MUTED, SEQ, SERIES, rgba, style_figure

ROLES = ["CB", "FB", "DM", "CM", "AM", "WM", "W", "ST"]
N_SIM = 8


def universe_chart(df, color_by, me, sims, labels):
    fig = go.Figure()
    hover = ("<b>%{customdata[0]}</b><br>%{customdata[1]} · %{customdata[2]}<br>listed: %{customdata[3]} · "
             "model: %{customdata[4]}<br>xT per 90 %{customdata[5]:.3f}<extra></extra>")
    cd = lambda d: np.stack([d["display_name"], d["team"].fillna("?"), d["league"], d["role_name"],  # noqa: E731
                             d["pred_name"], d["xt_p90"].fillna(0)], axis=1)
    if color_by == "Listed role":
        groups = [(labels[r], df[df["role"] == r], SERIES[i]) for i, r in enumerate(ROLES)]
        groups.append(("goalkeeper", df[df["role"] == "GK"], MUTED))
    elif color_by == "League":
        groups = [(lg, df[df["league"] == lg], cl.LEAGUE_COLOR[lg]) for lg in cl.LEAGUES]
    else:
        groups = []
        d = df[df["role"] != "GK"]
        fig.add_trace(go.Scatter(
            x=d["x"], y=d["y"], mode="markers", name="xT per 90", showlegend=False,
            marker=dict(size=7, color=d["xt_p90"], colorscale=SEQ, cmin=0, cmax=float(d["xt_p90"].quantile(0.98)),
                        colorbar=dict(title=dict(text="xT/90", font=dict(color=INK2)), thickness=10, len=0.7,
                                      outlinewidth=0, tickfont=dict(color=INK2)), line=dict(width=0)),
            customdata=cd(d), hovertemplate=hover))
        g = df[df["role"] == "GK"]
        fig.add_trace(go.Scatter(x=g["x"], y=g["y"], mode="markers", name="goalkeeper", marker=dict(
            size=6, color=rgba(MUTED, 0.5)), customdata=cd(g), hovertemplate=hover))
    for name, d, color in groups:
        if len(d):
            fig.add_trace(go.Scatter(x=d["x"], y=d["y"], mode="markers", name=name,
                                     marker=dict(size=7, color=rgba(color, 0.78), line=dict(width=0)),
                                     customdata=cd(d), hovertemplate=hover))
    if me is not None:
        for _, s in sims.iterrows():
            fig.add_trace(go.Scatter(x=[me["x"], s["x"]], y=[me["y"], s["y"]], mode="lines", showlegend=False,
                                     line=dict(color=rgba(INK, 0.35), width=1), hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=sims["x"], y=sims["y"], mode="markers+text", name=f"{N_SIM} closest fingerprints",
                                 text=[ui.esc(n.split()[-1]) for n in sims["display_name"]], textposition="top center",
                                 textfont=dict(size=10, color=INK2), customdata=cd(sims), hovertemplate=hover,
                                 marker=dict(size=13, color="rgba(0,0,0,0)", line=dict(color=INK2, width=1.5))))
        fig.add_trace(go.Scatter(x=[me["x"]], y=[me["y"]], mode="markers+text", name="selected",
                                 text=[ui.esc(me["display_name"])], textposition="bottom center",
                                 textfont=dict(size=13, color=INK), hoverinfo="skip",
                                 marker=dict(size=18, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5))))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False, scaleanchor="x", scaleratio=1)
    return style_figure(fig, 680)


def render(ctx):
    title, q = "Player universe", "Which players play alike — all four leagues on one map"
    pm, summ = cl.player_map()
    if pm is None or not cl.ready():
        ui.page_header(title, q)
        st.info("Run `python -m src.models.scouting.embedding` (after the fingerprint and role modules).",
                icon=":material/build:")
        return
    ui.page_header(title, q, context=[cl.CONTEXT, f"<b>{summ['n_players']:,}</b> player-seasons · t-SNE map"],
                   tag_keys=("sb", "desc"))
    ui.plain(ctx, "Every dot is a player. Players who do similar things in similar places sit close together, so "
                  "the map shows natural groups: centre-backs, full-backs, playmakers, strikers… Pick a player to see "
                  "who sits next to him.")
    body(ctx)


def body(ctx):
    """The page below its header; also the 'Player map' tab of the fans' Players page (fans: the player chosen on
    the other tabs, all four leagues, three plain key findings)."""
    fan = ui.is_fan()
    pm, summ = cl.player_map()
    if pm is None or not cl.ready():
        st.info("Player map not built yet.", icon=":material/build:")
        return
    allp = cl.players()
    df = allp.merge(pm, on=["league_key", "player_id"])
    rj, rp = cl.roles(), cl.role_probs()
    labels = rj["role_labels"] if rj else {r: r for r in ROLES}
    if rp is not None:
        df = df.merge(rp[["league_key", "player_id", "predicted"]], on=["league_key", "player_id"], how="left")
    else:
        df["predicted"] = np.nan
    df["role"] = np.where(df["group"] == "GK", "GK", df["position"].replace({"WB": "FB"}))
    df["role_name"] = df["role"].map({**labels, "GK": "goalkeeper"}).fillna(df["role"])
    df["pred_name"] = df["predicted"].map(labels).fillna("—")
    names = df.sort_values("xt_p90", ascending=False)["label"].tolist()
    default = next((n for n in names if n.startswith("Neymar ·")), names[0])
    with ui.toolbar("universe"):
        c1, c2, c3 = st.columns([1.4, 1.6, 1.2])
        if fan:
            pick = ui.pick_player(c1, names, default, key="pu_player", label="Highlight player")
            color_by = c2.segmented_control("Colour by", ["Listed role", "League"], default="Listed role",
                                            key="pu_color_fan") or "Listed role"
            leagues = cl.LEAGUES
        else:
            pick = c1.selectbox("Highlight player", names, index=names.index(default), key="pu_player")
            color_by = c2.segmented_control("Colour by", ["Listed role", "League", "xT per 90"], default="Listed role",
                                            key="pu_color") or "Listed role"
            leagues = c3.multiselect("Leagues", cl.LEAGUES, default=cl.LEAGUES, key="pu_leagues") or cl.LEAGUES
    shown = df[df["league"].isin(leagues)]
    me = df[df["label"] == pick].iloc[0]
    idx = int(allp.index[allp["label"] == pick][0])
    sims = cl.similar(allp, idx, n=N_SIM, same_group=False, exclude_team=False)
    sims = sims[["league_key", "player_id"]].merge(df, on=["league_key", "player_id"])
    # how many of his closest fingerprints are also among his closest points on the map?
    d2 = np.hypot(df["x"] - me["x"], df["y"] - me["y"])
    near_map = set(zip(df.loc[d2.nsmallest(N_SIM + 1).index, "league_key"], df.loc[d2.nsmallest(N_SIM + 1).index,
                                                                                     "player_id"]))
    agree = sum((r.league_key, r.player_id) in near_map for r in sims.itertuples())
    if fan:
        nb = sims.iloc[0] if len(sims) else None
        ui.takeaways([
            ("Players on the map", f"{len(shown):,}", "four leagues, 2015/16, at least 900 minutes"),
            (f"Closest to {me['display_name']}",
             f"{ui.esc(nb['display_name'])} · {ui.esc(nb['team'])}" if nb is not None else "—",
             "the most similar style of any position or league"),
            ("Left and right are different players",
             "two centre-back groups, two full-back groups" if summ.get("side_split") else "—",
             "the map separates left-sided and right-sided defenders on its own"),
        ])
    else:
        _analyst_takeaways(shown, summ, leagues, me, agree)
    _map_panel(me, labels, shown, color_by, sims)
    _limits(summ)


def _analyst_takeaways(shown, summ, leagues, me, agree):
    ui.takeaways([
        ("Players on the map", f"{len(shown):,}", f"of {summ['n_players']:,} with ≥ 900 minutes; "
                                                    f"{len(leagues)} league(s) shown"),
        ("Map neighbours are real", f"{summ['trustworthiness_k10']:.3f}",
         "trustworthiness (1 = no false neighbours among the 10 nearest on the map)"),
        ("…but not all of them", f"{summ['recall_at_10'] * 100:.0f} % kept",
         f"of each player's 10 closest fingerprints are among his 10 nearest points (chance "
         f"{summ['recall_chance'] * 100:.1f} %)"),
        ("Left and right are different players",
         "two centre-back groups, two full-back groups" if summ.get("side_split") else "—",
         (f"the map splits them by side: mean touch {summ['side_split']['CB']['touch_y'][0]:.0f} vs "
          f"{summ['side_split']['CB']['touch_y'][1]:.0f} (centre-backs) and {summ['side_split']['FB']['touch_y'][0]:.0f} "
          f"vs {summ['side_split']['FB']['touch_y'][1]:.0f} (full-backs) on an 80-wide pitch"
          if summ.get("side_split") else "")),
        (f"{ui.esc(me['display_name'])}", f"{agree} of {N_SIM} look-alikes nearby",
         "of his closest fingerprints (any position, any league) are also his nearest neighbours on the map"),
    ])


def _map_panel(me, labels, shown, color_by, sims):
    with ui.panel(f"{ui.esc(me['display_name'])} sits among {ui.esc(labels.get(me['role'], me['role']) if me['role'] != 'GK' else 'goalkeepers')}s"
                  if me["role"] != "GK" else f"{ui.esc(me['display_name'])}: goalkeeper",
                  "t-SNE map of the style fingerprints (cosine distance). Close dots = similar players. Lines join the "
                  f"selected player to his {N_SIM} closest fingerprints in the full space. Only neighbourhoods "
                  "mean something: distances between groups and the axes do not.", key="pu_map"):
        st.plotly_chart(universe_chart(shown, color_by, me, sims, labels), key="pu_map_fig")


def _limits(summ):
    ui.limitation(f"A 2-D map of a {summ.get('n_features', 52)}-dimensional fingerprint: it keeps local neighbourhoods (trustworthiness "
                  f"{summ['trustworthiness_k10']:.3f}) but loses about half of each player's true 10 nearest "
                  "(use Scout for exact look-alikes). Colours by listed role show what the map groups; the role "
                  "classifier on Scout measures it. Event data only, 2015/16.")
