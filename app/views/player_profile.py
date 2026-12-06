"""Player profile: role radar, like-for-like percentiles, similar players, partners, synergy and shots."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import BLUE, GRID, INK2, shot_map_figure, style_figure

AXES = ["creation", "progression", "threat", "runner_proxy", "retention", "defending"]
AXIS_LABEL = {"creation": "Creation", "progression": "Progression", "threat": "Threat", "runner_proxy": "Runner*",
              "retention": "Retention", "defending": "Defending"}
PER90 = {
    "xg_chain_p90": "xG chain", "np_xg_p90": "Non-penalty xG", "xa_p90": "xA (expected assists)",
    "key_passes_p90": "Key passes", "through_balls_p90": "Through balls", "progressive_passes_p90": "Progressive passes",
    "progressive_carries_p90": "Progressive carries", "successful_dribbles_p90": "Successful dribbles",
    "box_receptions_p90": "Receptions in the box", "progressive_receptions_p90": "Progressive receptions",
    "pressures_p90": "Pressures", "tackles_p90": "Tackles", "interceptions_p90": "Interceptions",
    "recoveries_p90": "Ball recoveries", "pass_completion": "Pass completion",
}
SIM_FEATURES = [c for c in PER90 if c != "pass_completion"] + ["passes_p90", "shots_p90", "blocks_p90"]
MIN_REGULAR = 900


@st.cache_data(show_spinner=False)
def _profiles(dataset):
    p = da.compat("season_role_profiles.csv").copy()
    p["group"] = p["position"].map(da.position_group)
    return p


@st.cache_data(show_spinner=False)
def _similarity(dataset):
    p = _profiles(dataset)
    pool = p[p["season_minutes"] >= MIN_REGULAR].reset_index(drop=True)
    x = pool[SIM_FEATURES].fillna(0).to_numpy(float)
    x = (x - x.mean(0)) / np.where(x.std(0) > 0, x.std(0), 1)
    x /= np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9)
    return pool, x


def render(ctx):
    profiles = _profiles(da.DATASET)
    ui.header("Player profile", "What a player does, compared like-for-like with players in the same position "
              "group, who does a similar job elsewhere, and who they combine with.",
              eyebrow=da.SHORT_LABEL.get(da.DATASET, da.DATASET))
    ui.tags("desc", "proxy")

    c1, c2, c3 = st.columns([1.1, 1.6, 1])
    team = c1.selectbox("Team", da.teams(), key="pp_team")
    tprof = profiles[profiles["team"] == team].sort_values("season_minutes", ascending=False)
    names = tprof["player"].tolist()
    mins = dict(zip(tprof["player"], tprof["season_minutes"]))
    regulars = tprof[tprof["season_minutes"] >= MIN_REGULAR]
    default = regulars.sort_values("creation", ascending=False)["player"].iloc[0] if len(regulars) else names[0]
    player = c2.selectbox("Player", names, index=names.index(default), key=f"pp_player_{team}",
                          format_func=lambda n: f"{n}  ·  {mins[n]:.0f} min",
                          help="Default: the team's top creator with at least 900 minutes.")
    me = tprof[tprof["player"] == player].iloc[0]
    group = me["group"]
    peers = profiles[(profiles["group"] == group) & (profiles["season_minutes"] >= MIN_REGULAR)]
    with c3:
        ui.card("Position group", f"{group} · StatsBomb main position: {me['position']}")

    shots = da.xg("primary_shot_predictions.csv")
    ps = shots[(shots["player_id"] == me["player_id"]) & (shots["team"] == team)] if shots is not None else None
    model_col = "xg_gbm" if shots is not None and "xg_gbm" in shots else "xg_mlp"
    apps = da.csv("appearances.csv")
    n_matches = apps[(apps["player_id"] == me["player_id"]) & (apps["team"] == team)]["match_id"].nunique()

    k = st.columns(5)
    k[0].metric("Minutes", f"{me['season_minutes']:.0f}", help=f"{n_matches} matches for {team}")
    k[1].metric("Goals (non-pen.)", int(ps.loc[ps["shot_type"] != "Penalty", "goal"].sum()) if ps is not None else "–")
    k[2].metric("Non-penalty xG", f"{ps.loc[ps['shot_type'] != 'Penalty', model_col].sum():.2f}" if ps is not None else "–",
                help="Project gradient-boosting xG (falls back to the MLP).")
    k[3].metric("xG chain / 90", f"{me['xg_chain_p90']:.2f}", help="xG of every shot in a possession the player took part in")
    k[4].metric("Peers compared", f"{len(peers)}", help=f"{group}s with ≥ {MIN_REGULAR} minutes in this dataset")
    if me["season_minutes"] < MIN_REGULAR:
        ui.limitation(f"Only {me['season_minutes']:.0f} minutes: per-90 rates and percentiles are noisy below "
                      f"{MIN_REGULAR} minutes.")
    if len(peers) < 10:
        ui.limitation(f"Only {len(peers)} {group.lower()}s reach {MIN_REGULAR} minutes in this dataset, so the "
                      "percentiles below are very coarse. In a single-team release opponents appear in one or two "
                      "matches only; switch to the Premier League dataset for a league-wide comparison.")

    left, right = st.columns([1, 1.15])
    with left:
        st.markdown("#### Role profile")
        avg = peers[AXES].mean()
        theta = [AXIS_LABEL[a] for a in AXES] + [AXIS_LABEL[AXES[0]]]
        fig = go.Figure()
        fig.add_trace(go.Scatterpolar(r=list(avg) + [avg.iloc[0]], theta=theta, name=f"{group} average",
                                      line=dict(color=INK2, width=2, dash="solid"), fill="none"))
        vals = [me[a] for a in AXES]
        fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta, name=player.split()[-1],
                                      line=dict(color=BLUE, width=2), fill="toself", fillcolor="rgba(51,140,237,0.18)"))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                     radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor=GRID, showline=False,
                                                     angle=30, tickangle=30, tickvals=[0.25, 0.5, 0.75],
                                                     tickfont=dict(color=INK2, size=9)),
                                     angularaxis=dict(gridcolor=GRID, linecolor=GRID)))
        st.plotly_chart(style_figure(fig, 360))
        st.caption("Axes are league-wide percentiles of composite role scores. *Runner = event-derived proxy "
                   "(receptions of through balls, progressive passes and in the box — where the ball arrived; no "
                   "tracking data).")
    with right:
        st.markdown(f"#### Per-90 percentiles vs {group.lower()}s")
        rows = []
        for col, label in PER90.items():
            if col in peers and pd.notna(me[col]):
                pct = float((peers[col] < me[col]).mean() + 0.5 * (peers[col] == me[col]).mean())
                rows.append((label, pct, me[col]))
        df = pd.DataFrame(rows, columns=["metric", "pct", "value"])
        fig = go.Figure(go.Bar(x=df["pct"] * 100, y=df["metric"], orientation="h", marker_color=BLUE,
                               marker_line_width=0, width=0.55, customdata=df["value"],
                               hovertemplate="%{y}: %{customdata:.2f} per 90<br>%{x:.0f}th percentile<extra></extra>"))
        fig.add_vline(x=50, line_color=INK2, line_width=1)
        fig.update_layout(xaxis=dict(range=[0, 100], title="percentile among peers (50 = median)"),
                          yaxis=dict(autorange="reversed"), bargap=0.35)
        st.plotly_chart(style_figure(fig, 400))

    a, b = st.columns(2)
    with a:
        st.markdown("#### Similar players (replacement lens)")
        pool, x = _similarity(da.DATASET)
        tgt = profiles[(profiles["player_id"] == me["player_id"]) & (profiles["team"] == team)]
        v = tgt[SIM_FEATURES].fillna(0).to_numpy(float)[0]
        raw = pool[SIM_FEATURES].fillna(0).to_numpy(float)
        v = (v - raw.mean(0)) / np.where(raw.std(0) > 0, raw.std(0), 1)
        v /= max(np.linalg.norm(v), 1e-9)
        sim = pool.assign(similarity=x @ v)
        sim = sim[sim["player_id"] != me["player_id"]].sort_values("similarity", ascending=False).head(8)
        st.dataframe(sim[["player", "team", "similarity"]].rename(columns={
            "player": "Player", "team": "Team", "similarity": "Similarity"}), hide_index=True,
            column_config={"Similarity": st.column_config.NumberColumn(format="%.2f", width=90)})
        st.caption(f"Cosine similarity of standardised per-90 profiles, players with ≥ {MIN_REGULAR} minutes in "
                   "this dataset. Similar = does a similar job; it says nothing about fit with team-mates.")
    with b:
        st.markdown("#### Most compatible team-mates (observed)")
        comp = da.compat("season_compatibility.csv")
        cp = comp[(comp["team"] == team) & (comp["status"] == "observed")
                  & ((comp["player_u"] == player) | (comp["player_v"] == player))].copy()
        cp["Partner"] = np.where(cp["player_u"] == player, cp["player_v"], cp["player_u"])
        st.dataframe(cp.sort_values("score_balanced", ascending=False).head(8)[
            ["Partner", "score_balanced", "shared_minutes"]]
            .rename(columns={"score_balanced": "Compatibility", "shared_minutes": "Shared min"}),
            hide_index=True, column_config={
                "Compatibility": st.column_config.NumberColumn(format="%.2f", width=110),
                "Shared min": st.column_config.NumberColumn(format="%.0f", width=90)})
        st.caption("Explainable experimental index (Player compatibility page). Pairs with ≥ 90 shared minutes.")

    synergy_section(team, player)

    if ps is not None and len(ps):
        st.markdown("#### Shots")
        l, r = st.columns([1.2, 1])
        with l:
            st.plotly_chart(shot_map_figure(ps, xg_col=model_col, height=460,
                                            title=f"{player} · {len(ps)} shots · size = model xG"))
        with r:
            by = ps.assign(kind=np.where(ps["shot_type"] == "Penalty", "Penalty", ps["body_part"]))
            summ = by.groupby("kind").agg(Shots=("goal", "size"), Goals=("goal", "sum"), xG=(model_col, "sum"),
                                          StatsBomb_xG=("statsbomb_xg", "sum")).reset_index().rename(
                columns={"kind": "Type", "StatsBomb_xG": "StatsBomb xG"})
            st.dataframe(summ, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                                for c in ["xG", "StatsBomb xG"]})
            np_ = ps[ps["shot_type"] != "Penalty"]
            diff = np_["goal"].sum() - np_[model_col].sum()
            ui.evidence([f"Non-penalty goals minus model xG: <b>{diff:+.2f}</b> over {len(np_)} shots. Finishing "
                         "over- or under-performance this small is mostly noise within one season."])


def synergy_section(team, player):
    syn, met = da.compat("season_synergy.csv"), da.compat("synergy_metrics.json")
    if syn is None or met is None:
        return
    st.markdown("#### Pair synergy: joint involvement beyond individual volume")
    ui.tags("stat", "desc")
    s = syn[(syn["team"] == team) & ((syn["player_u"] == player) | (syn["player_v"] == player))].copy()
    if s.empty:
        st.caption("No pair with enough shared minutes.")
        return
    s["Partner"] = np.where(s["player_u"] == player, s["player_v"], s["player_u"])
    view = s.sort_values("synergy_attack", ascending=False)[
        ["Partner", "shared_minutes", "reliability", "synergy_attack", "synergy_defence", "observed_p90_attack",
         "expected_p90_attack", "observed_p90_defence", "expected_p90_defence"]].rename(columns={
            "shared_minutes": "Shared min", "reliability": "Reliability",
            "observed_p90_attack": "Att. obs /90", "expected_p90_attack": "Att. exp /90",
            "synergy_attack": "Attack synergy", "observed_p90_defence": "Def. obs /90",
            "expected_p90_defence": "Def. exp /90", "synergy_defence": "Defence synergy"})
    st.dataframe(view, hide_index=True, column_config={
        **{c: st.column_config.NumberColumn(format="%.2f") for c in view.columns if c not in ("Partner", "Shared min")},
        "Shared min": st.column_config.NumberColumn(format="%.0f"),
        "Reliability": st.column_config.NumberColumn(format="%.2f"),
        "Att. obs /90": st.column_config.NumberColumn(format="%.2f", help="Observed: xG of shot-ending possessions "
                                                       "in which both players had an on-ball action, per 90 shared minutes"),
        "Att. exp /90": st.column_config.NumberColumn(format="%.2f", help="Joint rate expected from the two "
                                                       "players' individual involvement alone"),
        "Def. obs /90": st.column_config.NumberColumn(format="%.2f", help="Observed: opponent possessions ending in "
                                                       "an open-play regain where both players made a defensive "
                                                       "action, per 90 shared minutes"),
        "Def. exp /90": st.column_config.NumberColumn(format="%.2f", help="Joint rate expected from individual "
                                                       "involvement alone")})
    pa, pd_ = met["targets"]["attack"]["persistence"], met["targets"]["defence"]["persistence"]
    ui.limitation(
        "Synergy = observed joint rate ÷ the rate expected from the two players' individual involvement (1 = as "
        "expected), shrunk towards 1 for short shared histories. It is <b>descriptive</b>: tested on later matches, "
        f"a pair's past synergy barely predicts its future synergy (Spearman {pa['spearman']:.2f} "
        f"[{pa['spearman_ci95'][0]:.2f}, {pa['spearman_ci95'][1]:.2f}] attack, {pd_['spearman']:.2f} "
        f"[{pd_['spearman_ci95'][0]:.2f}, {pd_['spearman_ci95'][1]:.2f}] defence). Do not read it as a stable trait.")
