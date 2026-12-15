"""Players (Fan view only): find any player of the four 2015/16 leagues, see what he was good at and who plays like
him, find a replacement for a player who leaves, and browse the map of all players — one page with three tabs. The
Analyst view keeps the separate Scout, Replace a player and Player universe pages."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import GRID, INK, INK2, SERIES, SURFACE, style_figure
from views import recruit, scout, universe

# the pizza: percentile column, plain label, group. Percentiles are within the player's position group (attackers,
# midfielders or defenders of all four leagues with >= 900 minutes); every measure is per 90 minutes except passing.
PIZZA = [
    ("npxg_p90_pct", "Chances for<br>himself", "Attacking"),
    ("xa_p90_pct", "Chances for<br>others", "Attacking"),
    ("box_entries_p90_pct", "Getting into<br>the box", "Attacking"),
    ("xt_pass_p90_pct", "Passing into<br>danger", "On the ball"),
    ("xt_carry_p90_pct", "Carrying into<br>danger", "On the ball"),
    ("prog_passes_p90_pct", "Forward passes", "On the ball"),
    ("prog_carries_p90_pct", "Runs with<br>the ball", "On the ball"),
    ("pass_completion_pct", "Safe passing", "On the ball"),
    ("pressures_p90_pct", "Pressing", "Defending"),
    ("interceptions_p90_pct", "Interceptions", "Defending"),
    ("ball_recoveries_p90_pct", "Winning the<br>ball back", "Defending"),
]
GROUP_COLOR = {"Attacking": SERIES[0], "On the ball": SERIES[1], "Defending": SERIES[2]}
TABS = ["Find a player", "Replace a player", "Player map"]


def top_share(p):
    """A percentile as 'top x %' (percentile 99.6 -> top 1 %, never 'better than 100 %')."""
    return f"top {max(1, int(100 - p + 0.5))} %"


def pizza_rows(me):
    return [(lab, float(me[p]), grp) for p, lab, grp in PIZZA if p in me and pd.notna(me[p])]


def _plain(lab):
    return lab.replace("<br>", " ")


def pizza(me):
    """Percentile pizza: one slice per measure, length = percentile within the position group, colour = group."""
    rows = pizza_rows(me)
    peers = cl.GROUP_LABEL[me["group"]]
    fig = go.Figure()
    for grp, col in GROUP_COLOR.items():
        rs = [r for r in rows if r[2] == grp]
        fig.add_trace(go.Barpolar(
            r=[r[1] for r in rs], theta=[r[0] for r in rs], name=grp, customdata=[top_share(r[1]) for r in rs],
            marker=dict(color=col, line=dict(color=SURFACE, width=2)),
            hovertemplate=f"<b>%{{theta}}</b><br>percentile %{{r:.0f}}: %{{customdata}} of {peers}<extra></extra>"))
    fig.add_trace(go.Scatterpolar(
        r=[min(r[1] + 11, 112) for r in rows], theta=[r[0] for r in rows], mode="text", showlegend=False,
        text=[f"{r[1]:.0f}" for r in rows], textfont=dict(color=INK, size=12), hoverinfo="skip"))
    fig.update_layout(
        polar=dict(bgcolor="rgba(0,0,0,0)", hole=0.08,
                   radialaxis=dict(range=[0, 118], showticklabels=False, ticks="", gridcolor=GRID, showline=False,
                                   tickvals=[25, 50, 75, 100]),
                   angularaxis=dict(direction="clockwise", rotation=90, gridcolor=GRID, linecolor=GRID,
                                    tickfont=dict(color=INK2, size=11))),
        legend=dict(orientation="h", y=-0.08, x=0.5, xanchor="center"))
    fig = style_figure(fig, 470)
    fig.update_layout(margin=dict(l=66, r=66, t=34, b=40))        # room for the (two-line) slice names
    return fig


def _role(r):
    rj = cl.roles()
    labels = rj["role_labels"] if rj else {}
    return labels.get("FB" if r["position"] == "WB" else r["position"], str(r["position"]))


def find_tab(ctx, allp):
    outfield = allp[allp["group"].isin(["ATT", "MID", "DEF"])]
    labels = outfield.sort_values("xt_p90", ascending=False)["label"].tolist()
    with ui.toolbar("pl_find"):
        c1, c2 = st.columns([1.6, 2])
        me_label = ui.pick_player(c1, labels, labels[0], key="pl_player", label="Player",
                                  help="Type any name. Players with at least 900 minutes in the Premier League, La Liga, "
                                       "Serie A or Ligue 1 in 2015/16.")
        c2.markdown('<p class="ss-side-label">2015/16 season</p>Every pass, dribble and shot of four leagues '
                    '(StatsBomb Open Data). Today\'s squads are not in the free data.', unsafe_allow_html=True)
    pool = allp.reset_index(drop=True)
    me = pool[pool["label"] == me_label].iloc[0]
    idx = int(pool.index[pool["label"] == me_label][0])
    peers = cl.GROUP_LABEL[me["group"]]
    n_peers = int((pool["group"] == me["group"]).sum())
    sims = cl.similar(pool, idx, n=8, same_group=True)
    rows = sorted(pizza_rows(me), key=lambda r: -r[1])
    summ = cl.shot_summary()
    shot = summ[(summ["league_key"] == me["league_key"]) & (summ["player_id"] == me["player_id"])]
    name = ui.esc(me["display_name"])
    items = [("Best at", f"{ui.esc(_plain(rows[0][0]))} · {ui.esc(_plain(rows[1][0]).lower())}",
              f"{top_share(rows[0][1])} and {top_share(rows[1][1])} of {peers} in four leagues")]
    if len(sims):
        items.append(("Plays most like", scout._who(sims.iloc[0]),
                      f"style match {sims.iloc[0]['similarity']:.2f} (1 = identical)"))
    if len(shot) and shot.iloc[0]["np_shots"] > 0:
        s = shot.iloc[0]
        g, x = int(s["np_goals"]), float(s["npxg"])
        word = "more than" if g > x + 1 else "fewer than" if g < x - 1 else "about what"
        items.append(("Goals vs chances", f"{g} goals from chances worth {x:.1f}",
                      f"{word} {'the chances were worth' if word == 'about what' else 'expected'}; penalties left out"))
    items.append(("Season", f"{me['minutes']:,.0f} minutes",
                  f"{ui.esc(me['team'])} ({cl.LEAGUE_SHORT[me['league']]}) · {ui.esc(_role(me))}"))
    ui.takeaways(items, title=f"{me['display_name']} in 2015/16")

    a, b = st.columns([1.15, 1])
    with a:
        with ui.panel(f"What {name} was good at",
                      f"Each slice compares him with the {n_peers:,} {peers} of the four leagues: 50 = average, "
                      "100 = the best. Per 90 minutes played (passing: share completed).", key="pl_pizza"):
            st.plotly_chart(pizza(me), key="pl_pizza_fig")
    with b:
        with ui.panel(f"Players who play most like {name}",
                      "Same kind of player, other teams: where they get the ball and how they pass, carry, shoot and "
                      "defend. 1 = identical style.", key="pl_sims"):
            view = sims[["display_name", "team", "league", "similarity"]].rename(columns={
                "display_name": "Player", "team": "Team", "league": "League", "similarity": "Style match"})
            st.dataframe(view, hide_index=True, height=332, column_config={
                "Style match": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

    box = ui.more("More about this player: where he stands, his best actions, form and shots", "pl_more")
    if box is not None:
        with box:
            df = pool[pool["group"] == me["group"]]
            top = df.loc[df["xt_p90"].idxmax()]
            with ui.panel(f"{scout._name(top)} moved the ball into danger most among {len(df):,} {peers}",
                          "Every dot is a player. Right = moves the ball into more dangerous places with passes and "
                          "carries (expected threat, xT); up = more and better chances for himself and others "
                          "(npxG + xA). Ringed = selected player.", key="pl_land"):
                st.plotly_chart(scout.landscape(df, me), key="pl_land_fig")
            acts = cl.top_actions()
            acts = acts[(acts["player_id"] == me["player_id"]) & (acts["league_key"] == me["league_key"])].head(30)
            if len(acts):
                with ui.panel(f"{name}'s {len(acts)} most dangerous passes and carries",
                              "Blue = passes, orange = carries; thicker = more danger added. Attacking left → right.",
                              key="pl_map"):
                    st.plotly_chart(scout.action_map(acts, me["display_name"]), key="pl_map_fig")
            scout.form_section(me, allp)
            scout.shot_section(me, allp)
    rid = cl.reid()["feature_sets"]["full"]["all_candidates"]
    ui.limitation(f"Event data from 2015/16 only, not today's squads. Positions are where a player had the ball or made "
                  "a defensive action, never runs without the ball. The style match is tested: from half a season, "
                  f"a player's style picks out his own other half {rid['top1'] * 100:.0f} % of the time among "
                  f"{rid['n_candidates']:,} players (chance: {rid['chance_top1'] * 100:.2f} %). It describes how a "
                  "player plays, not how he would fit a new team.")


def render(ctx):
    title, q = "Players · 2015/16", "Find any player: what was he good at, who plays like him, who could replace him?"
    if not cl.ready():
        ui.page_header(title, q)
        cl.missing_note()
        return
    allp = cl.players()
    ui.page_header(title, q, context=[cl.CONTEXT, f"<b>{len(allp):,}</b> players with ≥ 900 minutes"],
                   tag_keys=("sb", "stat"))
    if st.session_state.get("pl_tab") not in TABS:
        st.session_state["pl_tab"] = TABS[0]
    tabs = st.tabs(TABS, key="pl_tab", on_change="rerun")     # only the open tab is computed
    if tabs[0].open:
        with tabs[0]:
            find_tab(ctx, allp)
    if tabs[1].open:
        with tabs[1]:
            st.caption("Pick a team and a player who leaves: the players of four leagues who play the most like him.")
            recruit.body(ctx)
    if tabs[2].open:
        with tabs[2]:
            st.caption("Every player on one map: players who do similar things in similar places sit close together.")
            universe.body(ctx)
