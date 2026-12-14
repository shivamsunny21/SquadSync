"""Scout: threat-based player ratings and style look-alikes across four leagues (Premier League, La Liga,
Serie A, Ligue 1 2015/16)."""

import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import cross_league as cl
import ui
from src.viz.pitch import BLUE, GRID, INK, INK2, MUTED, ORANGE, pitch_figure, rgba, style_figure

PCT_METRICS = [
    ("xt_p90_pct", "xt_p90", "xT added (total)"), ("xt_pass_p90_pct", "xt_pass_p90", "xT from passes"),
    ("xt_carry_p90_pct", "xt_carry_p90", "xT from carries"), ("npxg_p90_pct", "npxg_p90", "Non-penalty xG"),
    ("xa_p90_pct", "xa_p90", "xA (expected assists)"), ("prog_passes_p90_pct", "prog_passes_p90", "Progressive passes"),
    ("prog_carries_p90_pct", "prog_carries_p90", "Progressive carries"),
    ("box_entries_p90_pct", "box_entries_p90", "Entries into the box"),
    ("pass_completion_pct", "pass_completion_rating", "Pass completion"),
    ("pressures_p90_pct", "pressures_p90", "Pressures"), ("interceptions_p90_pct", "interceptions_p90", "Interceptions"),
    ("ball_recoveries_p90_pct", "ball_recoveries_p90", "Ball recoveries"),
]
RADAR = [("xt_pass_p90_pct", "Passing threat"), ("xt_carry_p90_pct", "Carrying threat"), ("npxg_p90_pct", "Finishing"),
         ("xa_p90_pct", "Creating"), ("pass_completion_pct", "Security"), ("pressures_p90_pct", "Pressing"),
         ("interceptions_p90_pct", "Intercepting")]


def _name(r):
    return ui.esc(r["display_name"])


def _who(r):
    return f"{_name(r)} <span style='color:{INK2}'>· {ui.esc(r['team'])} ({cl.LEAGUE_SHORT[r['league']]})</span>"


def landscape(df, me):
    fig = go.Figure()
    for lg in cl.LEAGUES:
        d = df[df["league"] == lg]
        fig.add_trace(go.Scatter(
            x=d["xt_p90"], y=d["end_product_p90"], mode="markers", name=lg,
            marker=dict(color=rgba(cl.LEAGUE_COLOR[lg], 0.72), size=7, line=dict(color="#0e1117", width=0.6)),
            customdata=np.stack([d["display_name"], d["team"], d["position"], d["minutes"], d["npxg_p90"],
                                 d["xa_p90"]], axis=1),
            hovertemplate="<b>%{customdata[0]}</b> · %{customdata[1]} (%{customdata[2]})<br>xT added %{x:.3f} / 90"
                          "<br>npxG %{customdata[4]:.2f} + xA %{customdata[5]:.2f} / 90<br>%{customdata[3]:.0f} min"
                          "<extra></extra>"))
    top = pd.concat([df.nlargest(4, "xt_p90"), df.nlargest(3, "end_product_p90")]).drop_duplicates("label")
    for _, r in top.iterrows():
        if r["label"] == me["label"]:
            continue
        fig.add_annotation(x=r["xt_p90"], y=r["end_product_p90"], text=ui.esc(r["display_name"].split()[-1]),
                           showarrow=False, yshift=11, font=dict(size=11, color=INK2))
    fig.add_trace(go.Scatter(x=[me["xt_p90"]], y=[me["end_product_p90"]], mode="markers+text", showlegend=False,
                             text=[ui.esc(me["display_name"])], textposition="top center",
                             textfont=dict(color=INK, size=13),
                             marker=dict(size=17, color="rgba(0,0,0,0)", line=dict(color=INK, width=2.5)),
                             hoverinfo="skip"))
    for v, axis in [(df["xt_p90"].median(), "x"), (df["end_product_p90"].median(), "y")]:
        (fig.add_vline if axis == "x" else fig.add_hline)(v, line=dict(color=GRID, width=1, dash="dot"))
    fig.update_layout(xaxis_title="Ball progression: xT added by completed passes and carries, per 90",
                      yaxis_title="End product: npxG + xA per 90")
    return style_figure(fig, 470)


def action_map(acts, name):
    fig = pitch_figure(height=430)
    shown = set()
    vmax = max(float(acts["xt_added"].max()), 1e-6)
    for _, a in acts.iterrows():
        col = BLUE if a["type"] == "pass" else ORANGE
        w = 1.2 + 4.0 * a["xt_added"] / vmax
        kind = "Pass" if a["type"] == "pass" else "Carry"
        fig.add_trace(go.Scatter(
            x=[a["x"], a["end_x"]], y=[a["y"], a["end_y"]], mode="lines", line=dict(color=rgba(col, 0.85), width=w),
            name=kind, legendgroup=kind, showlegend=kind not in shown, hoverinfo="skip"))
        shown.add(kind)
        ang = math.degrees(math.atan2(a["end_x"] - a["x"], -(a["end_y"] - a["y"])))
        fig.add_trace(go.Scatter(
            x=[a["end_x"]], y=[a["end_y"]], mode="markers", showlegend=False, legendgroup=kind,
            marker=dict(symbol="arrow", angle=ang, size=6 + 6 * a["xt_added"] / vmax, color=col),
            hovertemplate=f"{kind} · xT +{a['xt_added']:.3f}<br>minute {a['elapsed']:.0f}<extra></extra>"))
    fig.update_layout(legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                      margin=dict(t=30))
    return fig


ZX, ZY = 6, 4
ZONE_RAMP = [[0.0, "#16263b"], [0.35, "#0f4a96"], [0.7, "#1b64be"], [1.0, "#338ced"]]


def zone_map(r, zmax):
    z = np.array([float(r[f"zone_{i}"]) for i in range(ZX * ZY)]).reshape(ZY, ZX)
    fig = pitch_figure(height=330)
    fig.add_trace(go.Heatmap(
        x=(np.arange(ZX) + 0.5) * 120 / ZX, y=(np.arange(ZY) + 0.5) * 80 / ZY, z=z * 100, zmin=0, zmax=zmax * 100,
        colorscale=ZONE_RAMP, showscale=False, xgap=3, ygap=3, opacity=0.95,
        text=[[f"{v * 100:.0f}%" for v in row] for row in z], texttemplate="%{text}",
        textfont=dict(color=INK, size=12), hovertemplate="%{z:.1f} % of on-ball actions<extra></extra>"))
    fig.data = (fig.data[-1],) + fig.data[:-1]
    fig.update_shapes(layer="above")
    fig.update_layout(showlegend=False)
    return fig


def percentile_bars(me):
    rows = [(lab, me[p], me.get(v, np.nan)) for p, v, lab in PCT_METRICS if p in me and not np.isnan(me[p])]
    fig = go.Figure(go.Bar(
        x=[r[1] for r in rows], y=[r[0] for r in rows], orientation="h", marker_line_width=0, width=0.62,
        marker_color=[BLUE if r[1] >= 50 else MUTED for r in rows],
        text=[f"{r[1]:.0f}" for r in rows], textposition="outside", textfont=dict(color=INK2, size=11),
        customdata=[r[2] for r in rows], cliponaxis=False,
        hovertemplate="%{y}: %{customdata:.3f}<br>%{x:.0f}th percentile<extra></extra>"))
    fig.add_vline(x=50, line_color=INK2, line_width=1)
    fig.update_layout(xaxis=dict(range=[0, 110], title="percentile within the position group"),
                      yaxis=dict(autorange="reversed"), bargap=0.3)
    return style_figure(fig, 430), sum(r[1] >= 50 for r in rows), len(rows)


def radar(me, other):
    theta = [lab for _, lab in RADAR] + [RADAR[0][1]]
    fig = go.Figure()
    for r, col, fill in [(other, ORANGE, 0.10), (me, BLUE, 0.20)]:
        vals = [float(r.get(k, 0) or 0) for k, _ in RADAR]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta, name=r["display_name"], fill="toself",
                                      line=dict(color=col, width=2), fillcolor=rgba(col, fill)))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                 radialaxis=dict(range=[0, 100], gridcolor=GRID, showline=False, angle=30, tickangle=30,
                                                 tickvals=[25, 50, 75], tickfont=dict(color=INK2, size=9)),
                                 angularaxis=dict(gridcolor=GRID, linecolor=GRID)))
    fig = style_figure(fig, 400)
    fig.update_layout(margin=dict(l=90, r=90, t=50, b=30))
    return fig


def reid_chart(r):
    sets = [("volume", "Volume only"), ("spatial", "Where on the pitch"), ("full", "Full fingerprint")]
    fig = go.Figure()
    for metric, lab, col in [("top1", "Top-1", BLUE), ("top5", "Top-5", ORANGE)]:
        res = [r["feature_sets"][k]["all_candidates"] for k, _ in sets]
        fig.add_trace(go.Bar(
            x=[s[1] for s in sets], y=[x[metric] * 100 for x in res], name=lab, marker_color=col, marker_line_width=0,
            error_y=dict(type="data", symmetric=False, color=INK2, thickness=1.2,
                         array=[(x[f"{metric}_ci95"][1] - x[metric]) * 100 for x in res],
                         arrayminus=[(x[metric] - x[f"{metric}_ci95"][0]) * 100 for x in res]),
            text=[f"{x[metric] * 100:.0f}%" for x in res], textposition="inside", insidetextanchor="start",
            textfont=dict(color="#0e1117", size=12)))
    fig.update_layout(barmode="group", yaxis=dict(title="% of players found again", range=[0, 80]), bargap=0.35)
    return style_figure(fig, 360)


ROLL = 5


def form_chart(pm, me, median):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=pm["match_date"], y=pm["xt"], name="xT added in the match", marker_color=rgba(BLUE, 0.5),
        marker_line_width=0, width=2.6 * 86_400_000, customdata=np.stack([pm["opp"], pm["minutes"], pm["npxg"] + pm["xa"]], axis=1),
        hovertemplate="%{x}<br>%{customdata[0]}<br>%{customdata[1]:.0f} min · xT %{y:.2f} · npxG+xA "
                      "%{customdata[2]:.2f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=pm["match_date"], y=pm["roll"], mode="lines", name=f"rolling {ROLL}-match xT per 90",
                             line=dict(color=INK, width=2.2), hovertemplate="%{y:.3f} xT per 90<extra></extra>"))
    fig.add_hline(median, line=dict(color=ORANGE, dash="dot", width=1.5),
                  annotation_text=f"{cl.GROUP_LABEL[me['group']][:-1]} median {median:.3f}/90",
                  annotation_font_color=INK2, annotation_position="top left")
    fig.update_layout(yaxis_title="xT", bargap=0.25, legend=dict(orientation="h", y=1.08, x=1, xanchor="right"))
    return style_figure(fig, 330)


def form_section(me, allp):
    pmall = cl.player_matches()
    if pmall is None or not cl.timeline_ready():
        return
    pm = pmall[(pmall["player_id"] == me["player_id"]) & (pmall["league_key"] == me["league_key"])]
    pm = pm[pm["minutes"] > 0].sort_values("match_date").copy()
    if len(pm) < ROLL:
        return
    meta = cl.timeline("meta").set_index("match_id")
    m = meta.reindex(pm["match_id"])
    home = (m["home_team"] == me["team"]).to_numpy()
    score = m["home_score"].astype("Int64").astype(str) + "–" + m["away_score"].astype("Int64").astype(str)
    where = np.where(home, "vs " + m["away_team"].astype(str), "at " + m["home_team"].astype(str))
    pm["opp"] = where + " (" + score.to_numpy() + ")"
    xt_r = pm["xt"].rolling(ROLL).sum()
    min_r = pm["minutes"].rolling(ROLL).sum()
    pm["roll"] = xt_r / min_r.clip(lower=1) * 90
    median = float(allp.loc[allp["group"] == me["group"], "xt_p90"].median())
    best = pm["roll"].idxmax()
    i = pm.index.get_loc(best)
    start = pm.iloc[max(0, i - ROLL + 1)]["match_date"]
    left, right = st.columns([1.55, 1])
    with left:
        _form_panel(me, pm, best, start, median)
    with right:
        role_panel(me)


def _form_panel(me, pm, best, start, median):
    with ui.panel(f"{_name(me)}'s best spell: {pm.loc[best, 'roll']:.2f} xT per 90 over {ROLL} matches "
                  f"({start} to {pm.loc[best, 'match_date']})",
                  f"Bars = xT added in each match ({len(pm)} appearances); line = rolling {ROLL}-match xT per 90; "
                  f"dotted = median of {cl.GROUP_LABEL[me['group']]} with ≥ 900 minutes. Single matches are noisy "
                  "(split-half reliability of season xT/90 is 0.81; one match is far less).", key="sc_form"):
        st.plotly_chart(form_chart(pm, me, median), key="sc_form_fig")


def role_panel(me):
    rj, rp = cl.roles(), cl.role_probs()
    if rj is None or rp is None:
        return
    row = rp[(rp["player_id"] == me["player_id"]) & (rp["league_key"] == me["league_key"])]
    if row.empty:
        st.caption("No role model for goalkeepers.")
        return
    row = row.iloc[0]
    labels = rj["role_labels"]
    pr = sorted(((r, float(row[f"p_{r}"])) for r in rj["roles"]), key=lambda t: -t[1])
    (r1, p1), (r2, p2) = pr[0], pr[1]
    with ui.panel(f"Plays as a {labels[r1]} ({p1 * 100:.0f} %), then {labels[r2]} ({p2 * 100:.0f} %)",
                  f"Role read from the style fingerprint alone by a model that never saw this player (out-of-fold). "
                  f"Listed position: {ui.esc(labels.get(row['role'], row['role']))}.", key="sc_role"):
        fig = go.Figure(go.Bar(
            x=[v * 100 for _, v in pr], y=[labels[r] for r, _ in pr], orientation="h", marker_line_width=0,
            marker_color=[BLUE if r == row["role"] else rgba(INK2, 0.5) for r, _ in pr], width=0.62,
            text=[f"{v * 100:.0f}%" for _, v in pr], textposition="outside", textfont=dict(color=INK2, size=11),
            cliponaxis=False, hovertemplate="%{y}: %{x:.1f} %<extra></extra>"))
        fig.update_layout(xaxis=dict(range=[0, 112], title="probability, % (blue = listed position)"),
                          yaxis=dict(autorange="reversed"), bargap=0.3)
        st.plotly_chart(style_figure(fig, 300), key="sc_role_fig")
        m = rj["models"]
        best, loc, d = m[rj["best"]], m["location_only"], rj["best_minus_location"]
        with ui.details("How good is the role model?", icon=":material/science:"):
            ui.evidence([
                f"<b>{rj['n_players']:,} outfield players</b>, 8 roles, 5-fold cross-validation with players held out.",
                f"Accuracy {best['accuracy'] * 100:.1f} % (macro-F1 {best['macro_f1']:.2f}) vs majority class "
                f"{m['majority']['accuracy'] * 100:.1f} % and a location-only model {loc['accuracy'] * 100:.1f} % "
                f"(macro-F1 {loc['macro_f1']:.2f}).",
                f"Fingerprint minus location-only: macro-F1 {d['macro_f1']:+.3f} "
                f"[{d['macro_f1_ci95'][0]:+.3f}, {d['macro_f1_ci95'][1]:+.3f}] — reliably better on the smaller roles; "
                f"accuracy {d['accuracy'] * 100:+.1f} points [{d['accuracy_ci95'][0] * 100:+.1f}, "
                f"{d['accuracy_ci95'][1] * 100:+.1f}] — borderline. Most of a role is where a player is.",
                "Hardest roles (F1): " + ", ".join(f"{labels[r]} {f:.2f}" for r, f in
                                                    sorted(rj["per_role_f1"].items(), key=lambda t: t[1])[:3]) + "."])


MIN_SHOTS = 20


def shot_quality_chart(peers, me):
    fig = go.Figure()
    o = peers[peers["player_id"] != me["player_id"]]
    fig.add_trace(go.Scatter(
        x=o["xg_per_shot"], y=o["shots_p90"], mode="markers", name="peers", showlegend=False,
        marker=dict(size=7, color=rgba(MUTED, 0.55), line=dict(width=0)),
        customdata=np.stack([o["label"], o["np_shots"], o["np_goals"]], axis=1),
        hovertemplate="<b>%{customdata[0]}</b><br>%{y:.2f} shots per 90 · %{x:.3f} npxG per shot<br>"
                      "%{customdata[1]} shots, %{customdata[2]} goals (non-penalty)<extra></extra>"))
    fig.add_vline(float(peers["xg_per_shot"].median()), line=dict(color=GRID, dash="dot"))
    fig.add_hline(float(peers["shots_p90"].median()), line=dict(color=GRID, dash="dot"))
    for _, r in pd.concat([peers.nlargest(3, "shots_p90"), peers.nlargest(2, "xg_per_shot")]).drop_duplicates(
            "player_id").iterrows():
        if r["player_id"] != me["player_id"]:
            fig.add_annotation(x=r["xg_per_shot"], y=r["shots_p90"], text=ui.esc(r["display_name"]), showarrow=False,
                               yshift=11, font=dict(size=10, color=INK2))
    m = peers[peers["player_id"] == me["player_id"]]
    if len(m):
        fig.add_trace(go.Scatter(x=m["xg_per_shot"], y=m["shots_p90"], mode="markers+text", showlegend=False,
                                 text=[ui.esc(me["display_name"])], textposition="top center",
                                 textfont=dict(color=INK, size=12),
                                 marker=dict(size=15, color=BLUE, line=dict(color=INK, width=2)),
                                 hovertemplate="%{y:.2f} shots per 90 · %{x:.3f} npxG per shot<extra></extra>"))
    fig.update_layout(xaxis_title="chance quality: npxG per shot (right = better chances)",
                      yaxis_title="volume: non-penalty shots per 90")
    return style_figure(fig, 430)


def shot_section(me, allp):
    if not cl.timeline_ready():
        return
    from views.opponent import ORIGINS, origin, shot_map
    shots, meta = cl.timeline("shots"), cl.timeline("meta")
    s = shots[(shots["player_id"] == me["player_id"])
              & shots["match_id"].isin(meta.loc[meta["league_key"] == me["league_key"], "match_id"])].copy()
    if len(s) < 5:
        return
    s["origin"] = origin(s)
    mt = meta.set_index("match_id")
    s["match_date"] = s["match_id"].map(mt["match_date"])
    home = s["match_id"].map(mt["home_team"])
    s["opp"] = np.where(home == s["team"], s["match_id"].map(mt["away_team"]), home)
    goals, xg = int(s["goal"].sum()), float(s["xg"].sum())
    pens = int(s["penalty"].astype(bool).sum())
    summ = cl.shot_summary()
    peers = allp[allp["group"] == me["group"]].merge(summ, on=["league_key", "player_id"])
    peers = peers[peers["np_shots"] >= MIN_SHOTS].copy()
    peers["shots_p90"] = peers["np_shots"] / peers["minutes"] * 90
    peers["xg_per_shot"] = peers["npxg"] / peers["np_shots"]
    left, right = st.columns([1, 1.25])
    with left:
        with ui.panel(f"{_name(me)}: {len(s)} shots, {goals} goals from {xg:.1f} xG ({goals - xg:+.1f})",
                      f"Every shot of the season (penalties included: {pens}); size = StatsBomb xG, stars = goals, "
                      "colour = how the possession began.", key="sc_shots"):
            st.plotly_chart(shot_map(s), key="sc_shots_fig")
    with right:
        mine = peers[peers["player_id"] == me["player_id"]]
        if len(mine):
            r = mine.iloc[0]
            qv = (peers["xg_per_shot"] < r["xg_per_shot"]).mean() * 100
            vv = (peers["shots_p90"] < r["shots_p90"]).mean() * 100
            head = (f"{_name(me)} shoots more than {vv:.0f} % of {cl.GROUP_LABEL[me['group']]} and gets better "
                    f"chances than {qv:.0f} %")
        else:
            head = f"Fewer than {MIN_SHOTS} non-penalty shots: too few to place against peers"
        with ui.panel(head, f"{cl.GROUP_LABEL[me['group']].capitalize()} of all four leagues with ≥ 900 minutes and "
                            f"≥ {MIN_SHOTS} non-penalty shots ({len(peers)}). Dotted lines = medians. Chance quality "
                            "is StatsBomb xG, so it says how good the chances were, not how well they were finished.",
                      key="sc_shotq"):
            st.plotly_chart(shot_quality_chart(peers, me), key="sc_shotq_fig")


def render(ctx):
    if not cl.ready():
        ui.page_header("Scout · four leagues", "Who adds the most threat, and who plays like the player you need?")
        cl.missing_note()
        return
    allp = cl.players()
    ui.page_header("Scout · four leagues", "Who adds the most threat, and who plays like the player you need?",
                   context=[cl.CONTEXT, f"<b>{len(allp):,}</b> players with ≥ 900 minutes"],
                   tag_keys=("sb", "stat", "desc"))
    ui.plain(ctx, "xT (expected threat) gives every pass and dribble a value: how much more likely a goal became because "
                  "the ball moved to a more dangerous place. Players on the right of the chart move the ball forward "
                  "best; players at the top shoot and create the best chances.")
    with ui.toolbar("scout"):
        c1, c2, c3 = st.columns([2.2, 1.6, 1.4])
        leagues = c1.multiselect("Leagues", cl.LEAGUES, default=cl.LEAGUES, key="sc_leagues")
        group = c2.segmented_control("Position group", ["ATT", "MID", "DEF"], default="ATT", key="sc_group",
                                     format_func=lambda g: cl.GROUP_LABEL[g].title())
        min_min = c3.slider("Minimum minutes", 900, 3000, 900, 100, key="sc_min")
    group = group or "ATT"
    df = allp[allp["league"].isin(leagues or cl.LEAGUES) & (allp["group"] == group) & (allp["minutes"] >= min_min)]
    if df.empty:
        st.info("No players match these filters.")
        return
    df = df.reset_index(drop=True)
    labels = df.sort_values("xt_p90", ascending=False)["label"].tolist()
    me_label = ui.pick_player(st, labels, labels[0], key=f"sc_player_{group}", label="Player",
                              help="Ranked by xT added per 90. Type to search any player in the filtered leagues.")
    me = df[df["label"] == me_label].iloc[0]
    pool = allp.reset_index(drop=True)
    pool_idx = int(pool.index[pool["label"] == me_label][0])
    sims = cl.similar(pool, pool_idx, n=10, same_group=True,
                      other_leagues=st.session_state.get("sc_other", False))
    top_x, top_y = df.loc[df["xt_p90"].idxmax()], df.loc[df["end_product_p90"].idxmax()]
    win = df.loc[df["ball_winning_p90"].idxmax()]
    rid = cl.reid()["feature_sets"]["full"]["all_candidates"]
    ui.takeaways([
        ("Top ball progressor", _who(top_x), f"{top_x['xt_p90']:.3f} xT added per 90"),
        ("Top end product", _who(top_y), f"{top_y['npxg_p90']:.2f} npxG + {top_y['xa_p90']:.2f} xA per 90"),
        ("Top ball-winner", _who(win), f"{win['ball_winning_p90']:.1f} interceptions + recoveries per 90"),
        (f"Plays most like {me['display_name']}", _who(sims.iloc[0]) if len(sims) else "—",
         f"style similarity {sims.iloc[0]['similarity']:.2f}" if len(sims) else ""),
    ])

    with ui.panel(f"{_name(top_x)} adds the most threat per 90 among {len(df):,} {cl.GROUP_LABEL[group]}",
                  "Every dot is a player-season. Right = moves the ball into more dangerous places (xT added by "
                  "completed open-play passes and carries); up = more shooting and chance quality (npxG + xA). "
                  "Dotted lines = medians; ringed = selected player.", key="sc_land"):
        st.plotly_chart(landscape(df, me), key="sc_land_fig")
        with ui.details(f"Full ranking of the {len(df):,} filtered {cl.GROUP_LABEL[group]} (sortable, CSV download)"):
            rank = df.sort_values("xt_p90", ascending=False)[[
                "display_name", "team", "league", "position", "country", "minutes", "xt_p90", "xt_pass_p90",
                "xt_carry_p90", "npxg_p90", "xa_p90", "prog_passes_p90", "prog_carries_p90", "box_entries_p90",
                "pressures_p90", "interceptions_p90"]].rename(columns={
                    "display_name": "Player", "team": "Team", "league": "League", "position": "Position",
                    "country": "Country", "minutes": "Minutes", "xt_p90": "xT/90", "xt_pass_p90": "xT pass/90",
                    "xt_carry_p90": "xT carry/90", "npxg_p90": "npxG/90", "xa_p90": "xA/90",
                    "prog_passes_p90": "Prog passes/90", "prog_carries_p90": "Prog carries/90",
                    "box_entries_p90": "Box entries/90", "pressures_p90": "Pressures/90",
                    "interceptions_p90": "Interceptions/90"})
            st.dataframe(rank.round(3), hide_index=True, height=360)
            st.download_button("Download CSV", rank.round(4).to_csv(index=False).encode("utf-8"),
                               file_name=f"squadsync_scout_{group.lower()}_2015_16.csv", mime="text/csv",
                               icon=":material/download:", key="sc_dl")

    left, right = st.columns([1, 1.15])
    with left:
        fig, above, n = percentile_bars(me)
        with ui.panel(f"{_name(me)}: above the median on {above} of {n} measures",
                      f"Percentiles among {cl.GROUP_LABEL[me['group']]} with ≥ 900 minutes in all four leagues; "
                      f"{me['minutes']:,.0f} minutes for {ui.esc(me['team'])} as {ui.esc(str(me['position']))}.",
                      key="sc_pct"):
            st.plotly_chart(fig, key="sc_pct_fig")
    with right:
        acts = cl.top_actions()
        acts = acts[(acts["player_id"] == me["player_id"]) & (acts["league_key"] == me["league_key"])].head(30)
        with ui.panel(f"{_name(me)}'s {len(acts)} most dangerous actions",
                      "Completed open-play passes (blue) and carries (orange) with the largest xT added in the season; "
                      "thicker = more threat added. Attacking left → right.", key="sc_map"):
            if len(acts):
                st.plotly_chart(action_map(acts, me["display_name"]), key="sc_map_fig")
            else:
                st.caption("No positively valued actions for this player.")

    form_section(me, allp)
    shot_section(me, allp)

    a, b = st.columns([1.25, 1])
    with a:
        with ui.panel(f"Players most like {_name(me)}",
                      "Cosine similarity of style fingerprints (volume, pitch zones and style, equally weighted), "
                      "same position group, other teams. A replacement lens: it says nothing about fit with new "
                      "team-mates, age, fee or injuries (not in the data).", key="sc_sim"):
            st.toggle("Only other leagues", key="sc_other")
            st.dataframe(sims[["display_name", "team", "league", "position", "minutes", "similarity", "xt_p90",
                               "end_product_p90"]].rename(columns={
                "display_name": "Player", "team": "Team", "league": "League", "position": "Pos", "minutes": "Min",
                "similarity": "Similarity", "xt_p90": "xT/90", "end_product_p90": "npxG+xA/90"}),
                hide_index=True, height=390,
                column_config={"Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                               "Min": st.column_config.NumberColumn(format="%.0f"),
                               "xT/90": st.column_config.NumberColumn(format="%.3f"),
                               "npxG+xA/90": st.column_config.NumberColumn(format="%.2f")})
    with b:
        same = pool[(pool["group"] == me["group"]) & (pool["label"] != me["label"])]
        opts = same.sort_values("xt_p90", ascending=False)["label"].tolist()
        default = sims.iloc[0]["label"] if len(sims) else opts[0]
        with ui.panel(f"Compare {_name(me)} with any {cl.GROUP_LABEL[me['group']][:-1]}",
                      "Defaults to the closest match. Percentiles within the position group, four leagues; blue = "
                      "selected player, orange = comparison.", key="sc_radar"):
            cmp_label = st.selectbox("Compare with", opts, index=opts.index(default) if default in opts else 0,
                                     key=f"sc_cmp_{me['league_key']}_{me['player_id']}")
            other = pool[pool["label"] == cmp_label].iloc[0]
            gaps = {lab: float(me.get(k, 0) or 0) - float(other.get(k, 0) or 0) for k, lab in RADAR}
            up, down = max(gaps, key=gaps.get), min(gaps, key=gaps.get)
            st.markdown(f"<div class='ss-note'>Biggest gaps: <b>{ui.esc(up.lower())}</b> "
                        f"({_name(me)} +{gaps[up]:.0f} percentile points) and <b>{ui.esc(down.lower())}</b> "
                        f"({_name(other)} +{-gaps[down]:.0f}).</div>", unsafe_allow_html=True)
            st.plotly_chart(radar(me, other), key="sc_radar_fig")

    overlap = sum(min(float(me[f"zone_{i}"]), float(other[f"zone_{i}"])) for i in range(ZX * ZY))
    zmax = max(max(float(me[f"zone_{i}"]), float(other[f"zone_{i}"])) for i in range(ZX * ZY))
    with ui.panel(f"Where {_name(me)} and {_name(other)} have the ball: {overlap * 100:.0f} % overlap",
                  "Share of each player's passes, carries and shots that start in each 20 × 20-yard zone (same colour "
                  "scale for both); attacking left → right, the team's left touchline at the top. Overlap = the share "
                  "of on-ball actions the two maps have in common.", key="sc_zones"):
        z1, z2 = st.columns(2)
        for col, r, colr in [(z1, me, BLUE), (z2, other, ORANGE)]:
            with col:
                st.markdown(f"<div class='ss-note'><span style='color:{colr}'>●</span> <b>{_name(r)}</b> · "
                            f"{ui.esc(r['team'])} · {ui.esc(str(r['position']))} · {r['minutes']:,.0f} min</div>",
                            unsafe_allow_html=True)
                st.plotly_chart(zone_map(r, zmax), key=f"sc_zone_{'a' if r is me else 'b'}")

    r = cl.reid()
    mv = r.get("cross_league_movers")
    with ui.panel(f"Why trust the look-alikes: the fingerprint finds the same player again {rid['top1'] * 100:.0f} % "
                  f"of the time among {rid['n_candidates']:,}",
                  f"Re-identification test: a player's fingerprint from matches before {r['split_date']} is matched "
                  f"against every player's fingerprint after it (≥ {r['min_minutes_each_half']} minutes in each half, "
                  f"{rid['n_players']:,} players). Bars = share found at rank 1 / in the top 5, with 95 % CIs; chance "
                  f"top-1 = {rid['chance_top1'] * 100:.2f} %.", key="sc_reid"):
        c1, c2 = st.columns([1.5, 1])
        with c1:
            st.plotly_chart(reid_chart(r), key="sc_reid_fig")
        with c2:
            g = r["feature_sets"]["full"]["same_position_group"]
            lines = [f"<b>Full fingerprint:</b> top-1 {rid['top1'] * 100:.1f} % "
                     f"[{rid['top1_ci95'][0] * 100:.1f}, {rid['top1_ci95'][1] * 100:.1f}], top-5 {rid['top5'] * 100:.1f} %, "
                     f"median rank {rid['median_rank']:.0f} of {rid['n_candidates']:,}.",
                     f"<b>Among the same position group only</b> (~{g['n_candidates']:.0f} candidates): top-1 "
                     f"{g['top1'] * 100:.1f} %, top-5 {g['top5'] * 100:.1f} %.",
                     "<b>Volume alone</b> (how much a player does) re-identifies far fewer players than volume + "
                     "where + how: style, not workload, is what makes a player recognisable."]
            if mv:
                lines.append(f"<b>Across leagues:</b> {mv['n_players']} players who moved between two of these "
                             f"leagues mid-season: median rank {mv['median_rank']:.0f} of ~{mv['n_candidates']:.0f} "
                             f"(top-5 {mv['top5'] * 100:.0f} %). A small sample — read as indicative.")
            ui.evidence(lines)
    ui.limitation("Event data only: positions are where a player had the ball or made a defensive action, never "
                  "off-ball runs. One historical season (2015/16) per league — not today's squads. Similarity "
                  "describes playing style; it does not predict how a player would fit a new team.")
