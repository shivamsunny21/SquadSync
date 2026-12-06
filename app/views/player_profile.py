"""Player profile: role radar, like-for-like percentiles, similar players, partners, synergy and shots."""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import BLUE, GRID, INK2, MUTED, shot_map_figure, style_figure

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


def _percentiles(me, peers):
    rows = []
    for col, label in PER90.items():
        if col in peers and pd.notna(me[col]) and len(peers):
            pct = float((peers[col] < me[col]).mean() + 0.5 * (peers[col] == me[col]).mean())
            rows.append((label, pct, me[col]))
    return pd.DataFrame(rows, columns=["metric", "pct", "value"])


def _similar(profiles, me, team):
    pool, x = _similarity(da.DATASET)
    tgt = profiles[(profiles["player_id"] == me["player_id"]) & (profiles["team"] == team)]
    v = tgt[SIM_FEATURES].fillna(0).to_numpy(float)[0]
    raw = pool[SIM_FEATURES].fillna(0).to_numpy(float)
    v = (v - raw.mean(0)) / np.where(raw.std(0) > 0, raw.std(0), 1)
    v /= max(np.linalg.norm(v), 1e-9)
    sim = pool.assign(similarity=x @ v)
    return sim[sim["player_id"] != me["player_id"]].sort_values("similarity", ascending=False).head(8)


def _partners(team, player):
    comp = da.compat("season_compatibility.csv")
    cp = comp[(comp["team"] == team) & (comp["status"] == "observed")
              & ((comp["player_u"] == player) | (comp["player_v"] == player))].copy()
    cp["Partner"] = np.where(cp["player_u"] == player, cp["player_v"], cp["player_u"])
    return cp.sort_values("score_balanced", ascending=False).head(8)


def render(ctx):
    profiles = _profiles(da.DATASET)
    team = ui.focus_team(ctx)
    ui.page_header("Player profile", "What does this player do, how does that compare with players in the same "
                   "position, and who does a similar job elsewhere?", ui.context(ctx), ("desc", "proxy"))
    tprof = profiles[profiles["team"] == team].sort_values("season_minutes", ascending=False)
    if tprof.empty:
        st.info(f"No season profiles for {team} (players need at least 90 minutes).")
        return
    names = tprof["player"].tolist()
    mins = dict(zip(tprof["player"], tprof["season_minutes"]))
    regulars = tprof[tprof["season_minutes"] >= MIN_REGULAR]
    default = regulars.sort_values("creation", ascending=False)["player"].iloc[0] if len(regulars) else names[0]

    with ui.toolbar():
        c1, c2 = st.columns([1.4, 1])
        player = ui.pick_player(c1, names, default, key=f"pp_player_{team}",
                                fmt=lambda n: f"{n}  ·  {mins[n]:.0f} min",
                                help="Default: the team's top creator with at least 900 minutes. The choice carries "
                                     "over to Player compatibility.")
        me = tprof[tprof["player"] == player].iloc[0]
        group = me["group"]
        c2.markdown(f'<p class="ss-side-label">Compared with</p><b>{ui.esc(group)}s</b> · StatsBomb main position '
                    f'{ui.esc(me["position"])}', unsafe_allow_html=True)
    peers = profiles[(profiles["group"] == group) & (profiles["season_minutes"] >= MIN_REGULAR)]
    pct = _percentiles(me, peers)
    sim = _similar(profiles, me, team)
    partners = _partners(team, player)

    items = []
    if len(pct):
        best, worst = pct.loc[pct["pct"].idxmax()], pct.loc[pct["pct"].idxmin()]
        items += [("Strongest per-90 area", ui.esc(best["metric"]),
                   f"{ui.ordinal(best['pct'] * 100)} percentile among {len(peers)} {ui.esc(group.lower())}s"),
                  ("Lowest per-90 area", ui.esc(worst["metric"]),
                   f"{ui.ordinal(worst['pct'] * 100)} percentile among the same peers")]
    if len(partners):
        p0 = partners.iloc[0]
        items.append(("Best observed partner", ui.esc(p0["Partner"]),
                      f"Compatibility {p0['score_balanced']:.2f} over {p0['shared_minutes']:.0f} shared minutes"))
    if len(sim):
        s0 = sim.iloc[0]
        items.append(("Most similar player", ui.esc(s0["player"]),
                      f"{ui.esc(da.short(s0['team']))} · cosine similarity {s0['similarity']:.2f} — a similar job, "
                      "not a fit"))
    ui.takeaways(items)

    shots = da.xg("primary_shot_predictions.csv")
    ps = shots[(shots["player_id"] == me["player_id"]) & (shots["team"] == team)] if shots is not None else None
    model_col = "xg_gbm" if shots is not None and "xg_gbm" in shots else "xg_mlp"
    apps = da.csv("appearances.csv")
    n_matches = apps[(apps["player_id"] == me["player_id"]) & (apps["team"] == team)]["match_id"].nunique()
    np_ = ps[ps["shot_type"] != "Penalty"] if ps is not None else None
    g, xg = (int(np_["goal"].sum()), float(np_[model_col].sum())) if np_ is not None else (None, None)
    chain_med = peers["xg_chain_p90"].median() if len(peers) else None
    ui.kpis([
        dict(label="Minutes", value=f"{me['season_minutes']:.0f}", help=f"{n_matches} matches for {team}"),
        dict(label="Non-penalty goals", value=g if g is not None else "–"),
        dict(label="Non-penalty xG", value=f"{xg:.2f}" if xg is not None else "–",
             **(dict(delta=f"{g - xg:+.2f}", delta_description="goals − xG", delta_color="off") if g is not None else {}),
             help="Project gradient-boosting xG (falls back to the MLP). Goals minus xG over one season is mostly noise."),
        dict(label="xG chain per 90", value=f"{me['xg_chain_p90']:.2f}",
             **(dict(delta=f"{me['xg_chain_p90'] - chain_med:+.2f}", delta_description="vs peer median")
                if chain_med is not None else {}),
             help="xG of every shot in a possession the player took part in"),
        dict(label="Peers compared", value=f"{len(peers)}", help=f"{group}s with ≥ {MIN_REGULAR} minutes in this dataset"),
    ])
    if me["season_minutes"] < MIN_REGULAR:
        ui.limitation(f"Only {me['season_minutes']:.0f} minutes: per-90 rates and percentiles are noisy below "
                      f"{MIN_REGULAR} minutes.")
    if len(peers) < 10:
        ui.limitation(f"Only {len(peers)} {group.lower()}s reach {MIN_REGULAR} minutes in this dataset, so the "
                      "percentiles below are very coarse. In a single-team release opponents appear in one or two "
                      "matches only; switch to the Premier League dataset for a league-wide comparison.")

    short = player.split()[-1]
    left, right = st.columns([1, 1.15])
    with left:
        top_ax = max(AXES, key=lambda a: me[a])
        with ui.panel(f"Highest role score: {AXIS_LABEL[top_ax].rstrip('*')} ({ui.ordinal(me[top_ax] * 100)} percentile)",
                      f"Six composite role scores as league-wide percentiles; grey = average {ui.esc(group.lower())}. "
                      "*Runner = event-derived proxy (where the ball arrived — no tracking data).", key="radar"):
            avg = peers[AXES].mean() if len(peers) else pd.Series({a: np.nan for a in AXES})
            theta = [AXIS_LABEL[a] for a in AXES] + [AXIS_LABEL[AXES[0]]]
            fig = go.Figure()
            fig.add_trace(go.Scatterpolar(r=list(avg) + [avg.iloc[0]], theta=theta, name=f"{group} average",
                                          line=dict(color=INK2, width=2), fill="none"))
            vals = [me[a] for a in AXES]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=theta, name=short,
                                          line=dict(color=BLUE, width=2), fill="toself",
                                          fillcolor="rgba(51,140,237,0.18)"))
            fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)",
                                         radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor=GRID, showline=False,
                                                         angle=30, tickangle=30, tickvals=[0.25, 0.5, 0.75],
                                                         tickfont=dict(color=INK2, size=9)),
                                         angularaxis=dict(gridcolor=GRID, linecolor=GRID)))
            st.plotly_chart(style_figure(fig, 380))
    with right:
        above = int((pct["pct"] >= 0.5).sum())
        with ui.panel(f"At or above the {ui.esc(group.lower())} median on {above} of {len(pct)} per-90 measures",
                      f"Percentile among {len(peers)} {ui.esc(group.lower())}s with ≥ {MIN_REGULAR} minutes; "
                      "blue = at or above the median (line). Hover for the raw per-90 value.", key="percentiles"):
            fig = go.Figure(go.Bar(
                x=pct["pct"] * 100, y=pct["metric"], orientation="h", marker_line_width=0, width=0.6,
                marker_color=[BLUE if p >= 0.5 else MUTED for p in pct["pct"]],
                text=[f"{p * 100:.0f}" for p in pct["pct"]], textposition="outside", textfont=dict(color=INK2, size=11),
                customdata=pct["value"], cliponaxis=False,
                hovertemplate="%{y}: %{customdata:.2f} per 90<br>%{x:.0f}th percentile<extra></extra>"))
            fig.add_vline(x=50, line_color=INK2, line_width=1)
            fig.update_layout(xaxis=dict(range=[0, 108], title="percentile among peers (50 = median)"),
                              yaxis=dict(autorange="reversed"), bargap=0.35)
            st.plotly_chart(style_figure(fig, 400))

    a, b = st.columns(2)
    with a:
        with ui.panel("Players who do a similar job", f"Cosine similarity of standardised per-90 profiles, players "
                      f"with ≥ {MIN_REGULAR} minutes. The replacement lens: says nothing about fit with team-mates.",
                      key="similar"):
            st.dataframe(sim[["player", "team", "similarity"]].rename(columns={
                "player": "Player", "team": "Team", "similarity": "Similarity"}), hide_index=True,
                column_config={"Player": st.column_config.TextColumn(width="medium"),
                               "Team": st.column_config.TextColumn(width="small"),
                               "Similarity": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f",
                                                                             width="medium")})
    with b:
        with ui.panel("Best-fitting team-mates (observed)", "Explainable experimental compatibility index, pairs with "
                      "≥ 90 shared minutes.", key="partners"):
            st.dataframe(partners[["Partner", "score_balanced", "shared_minutes"]].rename(
                columns={"score_balanced": "Compatibility", "shared_minutes": "Shared min"}), hide_index=True,
                column_config={"Compatibility": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                               "Shared min": st.column_config.NumberColumn(format="%.0f", width=90)})
            ui.page_link(ctx, "compatibility", f"Inspect {short}'s pairs in Player compatibility")

    synergy_section(team, player)

    if ps is not None and len(ps):
        diff = g - xg
        with ui.panel(f"{len(ps)} shots · {g} non-penalty goals from {xg:.2f} expected",
                      f"Marker size = model xG; hover a shot for details. Goals minus xG of {diff:+.2f} over "
                      f"{len(np_)} shots is mostly noise within one season.", key="shots"):
            l, r = st.columns([1.2, 1])
            with l:
                st.plotly_chart(shot_map_figure(ps, xg_col=model_col, height=440))
            with r:
                by = ps.assign(kind=np.where(ps["shot_type"] == "Penalty", "Penalty", ps["body_part"]))
                summ = by.groupby("kind").agg(Shots=("goal", "size"), Goals=("goal", "sum"), xG=(model_col, "sum"),
                                              StatsBomb_xG=("statsbomb_xg", "sum")).reset_index().rename(
                    columns={"kind": "Type", "StatsBomb_xG": "StatsBomb xG"})
                st.dataframe(summ, hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                                    for c in ["xG", "StatsBomb xG"]})


def synergy_section(team, player):
    syn, met = da.compat("season_synergy.csv"), da.compat("synergy_metrics.json")
    if syn is None or met is None:
        return
    s = syn[(syn["team"] == team) & ((syn["player_u"] == player) | (syn["player_v"] == player))].copy()
    with ui.panel("Pair synergy: joint involvement beyond individual volume",
                  "Synergy = observed joint rate ÷ the rate expected from the two players' individual involvement "
                  "(1 = as expected), shrunk towards 1 for short shared histories. " + ui.tag_html("stat")
                  + ui.tag_html("desc"), key="synergy"):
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
            "Descriptive only: tested on later matches, a pair's past synergy barely predicts its future synergy "
            f"(Spearman {pa['spearman']:.2f} [{pa['spearman_ci95'][0]:.2f}, {pa['spearman_ci95'][1]:.2f}] attack, "
            f"{pd_['spearman']:.2f} [{pd_['spearman_ci95'][0]:.2f}, {pd_['spearman_ci95'][1]:.2f}] defence). "
            "Do not read it as a stable trait.")
