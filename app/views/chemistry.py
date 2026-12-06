import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.analytics import team_chemistry as tc
from src.viz.pitch import BLUE, ORANGE, passing_network_figure, style_figure

METRIC_LABEL = {
    "players": "Players", "links": "Directed links", "completed_passes": "Completed passes",
    "density": "Density", "weighted_density": "Weighted density",
    "global_efficiency_weighted": "Weighted global efficiency", "reciprocity": "Reciprocity",
    "avg_clustering_weighted": "Weighted clustering", "largest_scc_share": "Largest strongly-connected share",
    "strength_centralization": "Strength centralisation",
}


@st.cache_data(show_spinner=False, max_entries=32)
def network(dataset, match_id, team, window):
    passes, apps, roles = da.csv("passes.csv"), da.csv("appearances.csv"), da.csv("player_match_roles.csv")
    p, cutoff = tc.match_passes(passes, apps, match_id, team, window)
    G = tc.build_graph(p)
    players = tc.player_metrics(G, p)
    links = tc.link_table(G, players, tc.touch_positions(roles, match_id, team))
    return p, G, players, links, cutoff


def render(ctx):
    ui.header("Team chemistry & key players", "Weighted passing networks: who connects the team, which links are "
              "strong, weak or underused, and how much of the structure runs through each player.",
              eyebrow=da.SHORT_LABEL.get(da.DATASET, da.DATASET))
    ui.tags("graph")
    ui.plain(ctx, "Each circle is a player at their average on-ball position; lines are completed passes between "
                  "them (thicker = more). Removing a player shows how much of the passing structure ran through them.")
    c0, c1, c2, c3, c4 = st.columns([1.1, 2.2, 1, 1, 1])
    club = c0.selectbox("Team", da.teams(), key="ch_club")
    m = da.match_options(club)
    label = c1.selectbox(f"Match ({len(m)})", m["label"].tolist(), index=len(m) - 1, key=f"ch_match_{club}")
    row = m[m["label"] == label].iloc[0]
    opponent = row["away_team"] if row["home_team"] == club else row["home_team"]
    team = c2.radio("Network of", [club, opponent], key=f"ch_side_{club}")
    window = c3.radio("Window", ["first_sub", "full"], format_func=lambda w: "Until 1st sub" if w == "first_sub" else "Full match",
                      key="ch_window")
    min_passes = c4.slider("Draw links ≥", 1, 10, 3, key="ch_min")

    p, G, players, links, cutoff = network(da.DATASET, int(row["match_id"]), team, window)
    if G.number_of_nodes() < 3:
        st.warning("Not enough passes in this window.")
        return
    tm = tc.team_metrics(G)
    period = f"0–{cutoff:.0f} min (first substitution)" if cutoff else "full match"

    focus = st.selectbox("Focus player", ["—"] + players["player"].tolist(), key=f"ch_focus_{row['match_id']}_{team}")
    focus = None if focus == "—" else focus

    left, right = st.columns([1.6, 1])
    with left:
        fig = passing_network_figure(players, links, min_passes=min_passes, highlight=focus,
                                     title=f"{team} · {period} · {tm['completed_passes']} completed passes")
        st.plotly_chart(fig)
    with right:
        a, b = st.columns(2)
        a.metric("Density", f"{tm['density']:.2f}")
        b.metric("Weighted efficiency", f"{tm['global_efficiency_weighted']:.2f}")
        a.metric("Reciprocity", f"{tm['reciprocity']:.2f}")
        b.metric("Strength centralisation", f"{tm['strength_centralization']:.0%}")
        st.markdown("**Evidence summary**")
        ui.evidence(tc.evidence_summary(p, G, players, links))

    st.markdown("#### Player network importance")
    show = players[["player", "passes_made", "passes_received", "weighted_degree", "weighted_degree_share",
                    "betweenness_weighted", "betweenness_unweighted", "pagerank"]].rename(columns={
        "player": "Player", "passes_made": "Made", "passes_received": "Received", "weighted_degree": "Weighted degree",
        "weighted_degree_share": "Share of passing", "betweenness_weighted": "Betweenness (weighted)",
        "betweenness_unweighted": "Betweenness (unweighted)", "pagerank": "PageRank"})
    st.dataframe(show, hide_index=True, column_config={
        "Share of passing": st.column_config.ProgressColumn(min_value=0, max_value=float(show["Share of passing"].max()), format="%.2f"),
        "Betweenness (weighted)": st.column_config.NumberColumn(format="%.3f"),
        "Betweenness (unweighted)": st.column_config.NumberColumn(format="%.3f"),
        "PageRank": st.column_config.NumberColumn(format="%.3f")})
    with st.expander("Strong, weak and underused links", expanded=ctx["coach"]):
        t1, t2, t3 = st.tabs(["Strongest", "Weakest", "Underused (close together, few passes)"])
        cols = ["player_a", "player_b", "a_to_b", "b_to_a", "total", "avg_position_distance", "strength"]
        cfg = {"avg_position_distance": st.column_config.NumberColumn("avg distance (yd)", format="%.1f")}
        t1.dataframe(links.head(10)[cols], hide_index=True, column_config=cfg)
        t2.dataframe(links[links["strength"] == "weak"].sort_values("total").head(10)[cols], hide_index=True, column_config=cfg)
        t3.dataframe(links[links["underused"]][cols], hide_index=True, column_config=cfg)
        st.caption("Distance between players uses average on-ball locations (all touches), "
                   "not pass origins, which kick-offs distort for strikers.")

    st.markdown("#### Player-removal scenario (structural simulation)")
    ui.limitation("Removing a node deletes that player's passes and re-measures the network. Real teams re-route "
                  "play, so this is a structural sensitivity analysis — not a prediction of performance or results.")
    removed = st.selectbox("Remove player", players["player"].tolist(), key=f"ch_remove_{row['match_id']}_{team}")
    sim = tc.simulate_removal(G, removed)
    a, b, c, d = st.columns(4)
    a.metric("Pass involvements lost", f"{sim['lost_pass_volume']}", f"{-100 * sim['lost_share']:.0f}% of all",
             delta_color="off", help="Completed passes made or received by the removed player (each pass counts "
                                     "for both ends, so the shares of all players sum to 100 %).")
    b.metric("Team-mates' passing efficiency", f"{sim['remaining_efficiency_after']:.2f}",
             f"{-sim['remaining_efficiency_drop_pct']:+.1f}%",
             help="Weighted global efficiency among the REMAINING players, before vs after the removal (same "
                  "pairs both times). Never improves: removing a player can only lengthen passing paths.")
    c.metric("Density", f"{sim['after']['density']:.2f}", f"{sim['delta_pct']['density']:+.1f}%", delta_color="off")
    d.metric("New bridge (betweenness)", (sim["new_hub_by_betweenness"] or "-").split()[-1])

    l2, r2 = st.columns([1.4, 1])
    with l2:
        H = G.copy()
        H.remove_node(removed)
        after_players = tc.player_metrics(H, p[(p["player"] != removed) & (p["pass_recipient"] != removed)])
        after_links = links[(links["player_a"] != removed) & (links["player_b"] != removed)]
        st.plotly_chart(passing_network_figure(after_players, after_links, min_passes=min_passes,
                                               title=f"Network without {removed}", height=470))
    with r2:
        comp = pd.DataFrame({"Metric": [METRIC_LABEL[k] for k in sim["before"]],
                             "Before": list(sim["before"].values()),
                             "After": [sim["after"][k] for k in sim["before"]],
                             "Δ %": [sim["delta_pct"][k] for k in sim["before"]]})
        st.dataframe(comp, hide_index=True, column_config={
            "Before": st.column_config.NumberColumn(format="%.3f"), "After": st.column_config.NumberColumn(format="%.3f"),
            "Δ %": st.column_config.NumberColumn(format="%+.1f")})
        st.caption("Whole-network metrics; 'after' is measured on the smaller network, so efficiency here is not "
                   "a same-pairs comparison (use the team-mates' efficiency metric above).")
        gain = ", ".join(f"{v.split()[-1]} (+{d:.3f})" for v, d in sim["betweenness_gainers"] if d > 0)
        ui.evidence([f"Betweenness gainers after removal: {gain or 'none'}.",
                     f"Least-connected after removal: {', '.join(v.split()[-1] for v in sim['least_connected_after'])}."])

    rank = tc.removal_ranking(G)
    fig = go.Figure(go.Bar(x=rank["efficiency_drop_pct"], y=[r.split()[-1] for r in rank["player"]], orientation="h",
                           marker_color=[ORANGE if r == removed else BLUE for r in rank["player"]],
                           marker_line_width=0, width=0.6,
                           hovertemplate="%{y}: %{x:.1f}% drop<extra></extra>"))
    fig.update_layout(title="Structural keystones: drop in team-mates' passing efficiency when each player is removed",
                      xaxis_title="% efficiency drop among the remaining players", yaxis=dict(autorange="reversed"))
    st.plotly_chart(style_figure(fig, 380))

    gnn_section(ctx, team, removed, players, links)


def gnn_section(ctx, team, removed, players, links):
    st.markdown("#### GNN-derived context (experimental, season level)")
    ui.tags("gnn", "rule")
    st.caption("Separate from the graph theory above. Uses season-level model outputs from the Player compatibility "
               "page.")
    comp = da.compat("season_compatibility.csv")
    profiles = da.compat("season_role_profiles.csv")
    gpairs = da.gnn("t3", "season_pair_scores.csv")
    tcomp, tprof = comp[comp["team"] == team], profiles[profiles["team"] == team].set_index("player")
    on_pitch = set(players["player"]) - {removed}

    a, b = st.columns(2)
    with a:
        st.markdown(f"**Candidate structural replacements for {removed}**")
        if removed in tprof.index:
            axes = ["creation", "progression", "threat", "runner_proxy", "retention", "defending"]
            target = tprof.loc[removed, axes].to_numpy(float)
            rows = []
            for name in tprof.index:
                if name == removed or name in on_pitch:
                    continue
                v = tprof.loc[name, axes].to_numpy(float)
                sim = 1 - np.abs(v - target).mean()
                pv = tcomp[((tcomp["player_u"] == name) & tcomp["player_v"].isin(on_pitch))
                           | ((tcomp["player_v"] == name) & tcomp["player_u"].isin(on_pitch))]
                rows.append({"Player": name, "Position": tprof.loc[name, "position"],
                             "Role similarity to removed": sim,
                             "Mean compatibility with remaining XI": pv["score_balanced"].mean() if len(pv) else np.nan,
                             "Observed pairs": int((pv["status"] == "observed").sum())})
            if rows:
                df = pd.DataFrame(rows)
                df["Combined"] = 0.6 * df["Role similarity to removed"] + 0.4 * df["Mean compatibility with remaining XI"].fillna(0.5)
                st.dataframe(df.sort_values("Combined", ascending=False).head(8), hide_index=True,
                             column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                            ["Role similarity to removed", "Mean compatibility with remaining XI", "Combined"]})
            st.caption("Similarity (same job) is the right lens for a replacement; compatibility checks fit with the "
                       "players who remain. Squad players not on the pitch in this window only.")
        else:
            st.info("No season profile for this player (< 90 minutes).")
    with b:
        st.markdown("**Observed links vs model expectations**")
        names = set(players["player"])
        gp = gpairs[(gpairs["team"] == team) & gpairs["player_u"].isin(names) & gpairs["player_v"].isin(names)]
        key = {tuple(sorted((r.player_u, r.player_v))): r.gcn_strong_link_prob for r in gp.itertuples()}
        ck = {tuple(sorted((r.player_u, r.player_v))): r.score_balanced for r in tcomp.itertuples()}
        lk = links.copy()
        lk["GCN P(strong link)"] = [key.get(tuple(sorted((x, y))), np.nan) for x, y in zip(lk["player_a"], lk["player_b"])]
        lk["Compatibility"] = [ck.get(tuple(sorted((x, y))), np.nan) for x, y in zip(lk["player_a"], lk["player_b"])]
        st.dataframe(lk[["player_a", "player_b", "total", "GCN P(strong link)", "Compatibility"]].head(15),
                     hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                     for c in ["GCN P(strong link)", "Compatibility"]})
        st.caption("Low GCN probability on a strong observed link = the pair connected more than their season "
                   "profiles suggest (and vice versa). Experimental, descriptive.")
