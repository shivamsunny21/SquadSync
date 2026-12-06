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


def _last(name):
    return name.split()[-1]


def render(ctx):
    ui.page_header("Team chemistry", "Who connects the team, which links carry the play — and what happens to the "
                   "passing structure if a player is missing?", ui.context(ctx), ("graph",))
    ui.plain(ctx, "Each circle is a player at their average on-ball position; lines are completed passes between "
                  "them (thicker = more). Removing a player shows how much of the passing structure ran through them.")
    club = ui.focus_team(ctx)
    m = da.match_options(club)
    with ui.toolbar("ch"):
        c1, c2, c3, c4 = st.columns([2.3, 1.3, 1.1, 1])
        label = c1.selectbox(f"Match ({len(m)})", m["label"].tolist(), index=len(m) - 1, key=f"ch_match_{club}")
        row = m[m["label"] == label].iloc[0]
        opponent = row["away_team"] if row["home_team"] == club else row["home_team"]
        team = c2.radio("Network of", [club, opponent], key=f"ch_side_{club}", horizontal=True)
        window = c3.radio("Window", ["first_sub", "full"], key="ch_window",
                          format_func=lambda w: "Until 1st sub" if w == "first_sub" else "Full match")
        min_passes = c4.slider("Draw links ≥", 1, 10, 3, key="ch_min")

    p, G, players, links, cutoff = network(da.DATASET, int(row["match_id"]), team, window)
    if G.number_of_nodes() < 3:
        st.warning("Not enough passes in this window.")
        return
    tm = tc.team_metrics(G)
    period = f"0–{cutoff:.0f} min (until the first substitution)" if cutoff else "full match"
    rank = tc.removal_ranking(G)

    hub = players.sort_values("weighted_degree_share", ascending=False).iloc[0]
    bridge = players.sort_values("betweenness_weighted", ascending=False).iloc[0]
    key0 = rank.iloc[0]
    items = [("Most involved", ui.esc(hub["player"]),
              f"{hub['weighted_degree_share']:.0%} of all pass involvements ({hub['passes_made']} made, "
              f"{hub['passes_received']} received)"),
             ("Key bridge", ui.esc(bridge["player"]),
              f"Highest weighted betweenness ({bridge['betweenness_weighted']:.3f}): on the most short passing routes "
              "between team-mates"),
             ("Structural keystone", ui.esc(key0["player"]),
              f"Removing them cuts team-mates' passing efficiency by {key0['efficiency_drop_pct']:.1f} % "
              "(structural simulation)")]
    if len(links):
        l0 = links.iloc[0]
        items.append(("Strongest link", f"{ui.esc(_last(l0['player_a']))} ↔ {ui.esc(_last(l0['player_b']))}",
                      f"{l0['total']} completed passes ({l0['a_to_b']} one way, {l0['b_to_a']} the other)"))
    ui.takeaways(items, title=f"Key findings · {team}, {period}")

    left, right = st.columns([1.65, 1])
    with left:
        with ui.panel(f"{ui.esc(team)} completed {tm['completed_passes']} passes between {tm['players']} players",
                      f"{period.capitalize()} · links with ≥ {min_passes} passes drawn · node colour = weighted "
                      "betweenness.", key="ch_net"):
            focus = st.selectbox("Highlight a player", ["—"] + players["player"].tolist(),
                                 key=f"ch_focus_{row['match_id']}_{team}")
            focus = None if focus == "—" else focus
            st.plotly_chart(passing_network_figure(players, links, min_passes=min_passes, highlight=focus))
    with right:
        cent = tm["strength_centralization"]
        with ui.panel(f"Passing is {'concentrated on a few players' if cent >= 0.3 else 'spread across the team'}",
                      "Whole-network shape for this window, with an evidence summary from the same passes.",
                      key="ch_shape"):
            a, b = st.columns(2)
            a.metric("Density", f"{tm['density']:.2f}", border=True,
                     help="Share of all possible directed passing links that were used.")
            b.metric("Efficiency", f"{tm['global_efficiency_weighted']:.2f}", border=True,
                     help="Weighted global efficiency: how short the passing routes between players are, weighting by pass counts.")
            a.metric("Reciprocity", f"{tm['reciprocity']:.2f}", border=True,
                     help="Share of links that were used in both directions.")
            b.metric("Centralisation", f"{cent:.0%}", border=True,
                     help="Strength centralisation: 0 % = every player equally involved; higher = passing runs through a few players.")
            ui.evidence(tc.evidence_summary(p, G, players, links))

    tabs = st.tabs([":material/leaderboard: Player importance", ":material/link: Links",
                    ":material/person_remove: Removal scenario", ":material/hub: Season model context"])
    with tabs[0]:
        with ui.panel(f"{ui.esc(hub['player'])} was involved in the most passes; {ui.esc(bridge['player'])} bridged "
                      "the most routes", "Share of passing = (made + received) / (2 × completed passes). Betweenness "
                      "= share of shortest passing paths that run through the player.", key="ch_imp"):
            show = players[["player", "passes_made", "passes_received", "weighted_degree", "weighted_degree_share",
                            "betweenness_weighted", "betweenness_unweighted", "pagerank"]].rename(columns={
                "player": "Player", "passes_made": "Made", "passes_received": "Received",
                "weighted_degree": "Weighted degree", "weighted_degree_share": "Share of passing",
                "betweenness_weighted": "Betweenness (weighted)", "betweenness_unweighted": "Betweenness (unweighted)",
                "pagerank": "PageRank"})
            st.dataframe(show, hide_index=True, column_config={
                "Share of passing": st.column_config.ProgressColumn(
                    min_value=0, max_value=float(show["Share of passing"].max()), format="%.2f"),
                "Betweenness (weighted)": st.column_config.NumberColumn(format="%.3f"),
                "Betweenness (unweighted)": st.column_config.NumberColumn(format="%.3f"),
                "PageRank": st.column_config.NumberColumn(format="%.3f")})
    with tabs[1]:
        under = links[links["underused"]] if len(links) else links
        with ui.panel(f"{len(under)} underused link{'s' if len(under) != 1 else ''}: team-mates positioned close "
                      "together who rarely passed to each other", "Strong / weak = top quarter / bottom third of pass "
                      "totals in this window. Distances use average on-ball locations (all touches), not pass origins, "
                      "which kick-offs distort for strikers.", key="ch_links"):
            cols = ["player_a", "player_b", "a_to_b", "b_to_a", "total", "avg_position_distance", "strength"]
            cfg = {"player_a": "Player A", "player_b": "Player B", "a_to_b": "A → B", "b_to_a": "B → A",
                   "total": "Total", "strength": "Strength",
                   "avg_position_distance": st.column_config.NumberColumn("Avg distance (yd)", format="%.1f")}
            t1, t2, t3 = st.tabs(["Strongest", "Weakest", "Underused (close together, few passes)"])
            t1.dataframe(links.head(10)[cols], hide_index=True, column_config=cfg)
            t2.dataframe(links[links["strength"] == "weak"].sort_values("total").head(10)[cols], hide_index=True,
                         column_config=cfg)
            t3.dataframe(under[cols], hide_index=True, column_config=cfg)
    with tabs[2]:
        removal(ctx, p, G, players, links, rank, team, row, min_passes)
    with tabs[3]:
        removed = st.session_state.get(f"ch_remove_{row['match_id']}_{team}", rank.iloc[0]["player"])
        gnn_section(ctx, team, removed, players, links)


def removal(ctx, p, G, players, links, rank, team, row, min_passes):
    names = players["player"].tolist()
    with ui.toolbar("ch_rm"):
        c1, c2 = st.columns([1.2, 2])
        removed = c1.selectbox("Remove player", names, index=names.index(rank.iloc[0]["player"]),
                               key=f"ch_remove_{row['match_id']}_{team}",
                               help="Default: the structural keystone (largest efficiency drop).")
        c2.markdown('<p class="ss-side-label">What this is</p>Deletes the player\'s passes and re-measures the network '
                    '— a structural sensitivity analysis, not a prediction of performance or results.',
                    unsafe_allow_html=True)
    sim = tc.simulate_removal(G, removed)
    ui.kpis([
        dict(label="Pass involvements lost", value=f"{sim['lost_pass_volume']}",
             delta=f"{-100 * sim['lost_share']:.0f}% of all", delta_color="off",
             help="Completed passes made or received by the removed player (each pass counts for both ends, so the "
                  "shares of all players sum to 100 %)."),
        dict(label="Team-mates' passing efficiency", value=f"{sim['remaining_efficiency_after']:.2f}",
             delta=f"{-sim['remaining_efficiency_drop_pct']:+.1f}%",
             help="Weighted global efficiency among the REMAINING players, before vs after the removal (same pairs "
                  "both times). Never improves: removing a player can only lengthen passing paths."),
        dict(label="Density", value=f"{sim['after']['density']:.2f}", delta=f"{sim['delta_pct']['density']:+.1f}%",
             delta_color="off"),
        dict(label="New bridge (betweenness)", value=_last(sim["new_hub_by_betweenness"] or "-"))])

    l2, r2 = st.columns([1.4, 1])
    with l2:
        with ui.panel(f"Network without {ui.esc(removed)}", f"Same window and link threshold (≥ {min_passes}).",
                      key="ch_after"):
            H = G.copy()
            H.remove_node(removed)
            after_players = tc.player_metrics(H, p[(p["player"] != removed) & (p["pass_recipient"] != removed)])
            after_links = links[(links["player_a"] != removed) & (links["player_b"] != removed)]
            st.plotly_chart(passing_network_figure(after_players, after_links, min_passes=min_passes, height=470))
    with r2:
        with ui.panel("Before vs after", "Whole-network metrics; 'after' is measured on the smaller network, so "
                      "efficiency here is not a same-pairs comparison (use the team-mates' efficiency tile).",
                      key="ch_ba"):
            comp = pd.DataFrame({"Metric": [METRIC_LABEL[k] for k in sim["before"]],
                                 "Before": list(sim["before"].values()),
                                 "After": [sim["after"][k] for k in sim["before"]],
                                 "Δ %": [sim["delta_pct"][k] for k in sim["before"]]})
            st.dataframe(comp, hide_index=True, column_config={
                "Before": st.column_config.NumberColumn(format="%.3f"),
                "After": st.column_config.NumberColumn(format="%.3f"),
                "Δ %": st.column_config.NumberColumn(format="%+.1f")})
            gain = ", ".join(f"{_last(v)} (+{d:.3f})" for v, d in sim["betweenness_gainers"] if d > 0)
            ui.evidence([f"Betweenness gainers after removal: {gain or 'none'}.",
                         f"Least-connected after removal: {', '.join(_last(v) for v in sim['least_connected_after'])}."])

    k0 = rank.iloc[0]
    with ui.panel(f"Removing {ui.esc(k0['player'])} hurts team-mates' passing most "
                  f"({k0['efficiency_drop_pct']:.1f} % efficiency drop)",
                  "Drop in the remaining players' weighted passing efficiency when each player is removed; the "
                  "selected player in orange.", key="ch_rank"):
        fig = go.Figure(go.Bar(x=rank["efficiency_drop_pct"], y=[_last(r) for r in rank["player"]], orientation="h",
                               marker_color=[ORANGE if r == removed else BLUE for r in rank["player"]],
                               marker_line_width=0, width=0.6, text=[f"{v:.1f}%" for v in rank["efficiency_drop_pct"]],
                               textposition="outside", cliponaxis=False,
                               hovertemplate="%{y}: %{x:.1f}% drop<extra></extra>"))
        fig.update_layout(xaxis_title="% efficiency drop among the remaining players", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_figure(fig, 380))


def gnn_section(ctx, team, removed, players, links):
    comp = da.compat("season_compatibility.csv")
    profiles = da.compat("season_role_profiles.csv")
    gpairs = da.gnn("t3", "season_pair_scores.csv")
    tcomp, tprof = comp[comp["team"] == team], profiles[profiles["team"] == team].set_index("player")
    on_pitch = set(players["player"]) - {removed}
    st.caption("Separate from the match graph theory: season-level model outputs from the Player compatibility page. "
               + ui.tag_html("gnn") + ui.tag_html("rule"), unsafe_allow_html=True)

    a, b = st.columns(2)
    with a:
        with ui.panel(f"Who could fill {ui.esc(removed)}'s structural role?",
                      "Squad players not on the pitch in this window. Combined = 0.6 × role similarity (same job) + "
                      "0.4 × mean compatibility with the players who remain.", key="ch_repl"):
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
                    df["Combined"] = (0.6 * df["Role similarity to removed"]
                                      + 0.4 * df["Mean compatibility with remaining XI"].fillna(0.5))
                    st.dataframe(df.sort_values("Combined", ascending=False).head(8), hide_index=True,
                                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                                ["Role similarity to removed", "Mean compatibility with remaining XI",
                                                 "Combined"]})
                else:
                    st.caption("No unused squad players with a season profile.")
            else:
                st.info("No season profile for this player (< 90 minutes).")
    with b:
        with ui.panel("Observed links vs model expectations",
                      "Low GCN probability on a strong observed link = the pair connected more than their season "
                      "profiles suggest (and vice versa). Experimental, descriptive.", key="ch_vs"):
            names = set(players["player"])
            gp = gpairs[(gpairs["team"] == team) & gpairs["player_u"].isin(names) & gpairs["player_v"].isin(names)]
            key = {tuple(sorted((r.player_u, r.player_v))): r.gcn_strong_link_prob for r in gp.itertuples()}
            ck = {tuple(sorted((r.player_u, r.player_v))): r.score_balanced for r in tcomp.itertuples()}
            lk = links.copy()
            lk["GCN P(strong link)"] = [key.get(tuple(sorted((x, y))), np.nan)
                                        for x, y in zip(lk["player_a"], lk["player_b"])]
            lk["Compatibility"] = [ck.get(tuple(sorted((x, y))), np.nan) for x, y in zip(lk["player_a"], lk["player_b"])]
            st.dataframe(lk[["player_a", "player_b", "total", "GCN P(strong link)", "Compatibility"]].head(15)
                         .rename(columns={"player_a": "Player A", "player_b": "Player B", "total": "Passes"}),
                         hide_index=True, column_config={c: st.column_config.NumberColumn(format="%.2f")
                                                         for c in ["GCN P(strong link)", "Compatibility"]})
