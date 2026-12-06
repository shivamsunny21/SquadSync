"""
Team chemistry & key-player analysis on weighted passing graphs
(graph theory - NOT a learned model).

Reuses the existing functions in src/analytics/passing_network.py
(get_pass_connections, get_player_positions, calculate_network_metrics)
on locally stored passes, so no network call to StatsBomb is needed.

Player-removal scenarios are STRUCTURAL SIMULATIONS: the player's node and
links are deleted and the network is re-measured. They do not predict how
the team would actually re-route passes, nor match results.
"""

import math

import networkx as nx
import numpy as np
import pandas as pd

from src.analytics.passing_network import (
    calculate_network_metrics,
    get_pass_connections,
    get_player_positions,
    short_name,
)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

def match_passes(passes, appearances, match_id, team, window="first_sub"):
    """
    Completed passes of one team in one match, in the column format used by
    the existing passing_network.py functions (player, pass_recipient, location).

    window = "first_sub": until the team's first substitution (same convention
             as passing_network.load_passes - a stable XI)
             "full": whole match
    """
    p = passes[(passes["match_id"] == match_id) & (passes["team"] == team)]
    cutoff = None
    if window == "first_sub":
        apps = appearances[(appearances["match_id"] == match_id) & (appearances["team"] == team)]
        subs_on = apps.loc[apps["start_reason"].fillna("").str.startswith("Substitution"), "start"]
        cutoff = float(subs_on.min()) if len(subs_on) else None
        if cutoff is not None:
            p = p[p["elapsed"] < cutoff]
    p = p[p["pass_outcome"].isna()].dropna(subset=["player", "pass_recipient", "x", "y"]).copy()
    p["location"] = [[x, y] for x, y in zip(p["x"], p["y"])]
    p["type"] = "Pass"
    return p, cutoff


def build_graph(passes):
    connections = get_pass_connections(passes)
    G = nx.DiGraph()
    for _, r in connections.iterrows():
        w = int(r["pass_count"])
        G.add_edge(r["player"], r["pass_recipient"], weight=w, distance=1.0 / w)
    return G


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def weighted_global_efficiency(G, among=None):
    """
    Mean of 1 / shortest weighted distance (distance = 1 / passes) over ordered
    pairs (Latora & Marchiori). Unreachable pairs contribute 0.

    among: optional set of players; only ordered pairs of these players are
    averaged (paths may still run through anyone in G). Used by the removal
    analysis so that "before" and "after" are averaged over the SAME pairs.
    """
    nodes = set(G) if among is None else set(among) & set(G)
    n = len(nodes)
    if n < 2:
        return 0.0
    total = 0.0
    for src in nodes:
        for dst, d in nx.single_source_dijkstra_path_length(G, src, weight="distance").items():
            if dst != src and dst in nodes and d > 0:
                total += 1.0 / d
    return total / (n * (n - 1))


def team_metrics(G):
    n = G.number_of_nodes()
    total_w = sum(d["weight"] for _, _, d in G.edges(data=True))
    if n == 0:
        return {}
    strength = {v: G.in_degree(v, weight="weight") + G.out_degree(v, weight="weight") for v in G}
    max_s = max(strength.values()) if strength else 0
    # Freeman-type centralisation of node strength. Every pass adds to two
    # strengths, so the most centralised network (a star: every pass to or from
    # one hub) has sum(max_s - s) = (n - 2) * max_s. Normalising by that makes a
    # star exactly 100 % (the previous (n - 1) normaliser capped it at
    # (n - 2) / (n - 1), i.e. 90 % for 11 players).
    centralization = (sum(max_s - s for s in strength.values()) / ((n - 2) * max_s)) if n > 2 and max_s else 0.0
    sccs = list(nx.strongly_connected_components(G))
    undirected = G.to_undirected()
    return {
        "players": n,
        "links": G.number_of_edges(),
        "completed_passes": int(total_w),
        "density": nx.density(G),
        "weighted_density": total_w / (n * (n - 1)) if n > 1 else 0.0,
        "global_efficiency_weighted": weighted_global_efficiency(G),
        "reciprocity": nx.reciprocity(G) if G.number_of_edges() else 0.0,
        "avg_clustering_weighted": nx.average_clustering(undirected, weight="weight"),
        "largest_scc_share": max(len(c) for c in sccs) / n,
        "strength_centralization": centralization,
    }


def player_metrics(G, passes):
    if G.number_of_nodes() == 0:
        return pd.DataFrame()
    total_w = sum(d["weight"] for _, _, d in G.edges(data=True))
    betw_w = nx.betweenness_centrality(G, weight="distance", normalized=True)
    betw_u = nx.betweenness_centrality(G, normalized=True)
    pagerank = nx.pagerank(G, weight="weight")
    deg_c = nx.degree_centrality(G)
    positions = get_player_positions(passes).set_index("player")
    rows = []
    for v in G:
        out_w = G.out_degree(v, weight="weight")
        in_w = G.in_degree(v, weight="weight")
        rows.append({
            "player": v,
            "short_name": short_name(v),
            "passes_made": int(out_w),
            "passes_received": int(in_w),
            "weighted_degree": int(out_w + in_w),
            "weighted_degree_share": (out_w + in_w) / (2 * total_w) if total_w else 0.0,
            "degree_centrality": deg_c[v],
            "betweenness_weighted": betw_w[v],
            "betweenness_unweighted": betw_u[v],
            "pagerank": pagerank[v],
            "avg_x": positions.loc[v, "x"] if v in positions.index else np.nan,
            "avg_y": positions.loc[v, "y"] if v in positions.index else np.nan,
        })
    return pd.DataFrame(rows).sort_values("weighted_degree", ascending=False).reset_index(drop=True)


def touch_positions(roles, match_id, team):
    """
    Average on-ball location (passes, receptions, carries, shots ...) per player
    from player_match_roles.csv. More representative than average pass origin,
    which kick-offs drag towards the centre circle for strikers.
    """
    r = roles[(roles["match_id"] == match_id) & (roles["team"] == team) & (roles["touches"] > 0)]
    return pd.DataFrame({"player": r["player"], "avg_x": r["touch_x_sum"] / r["touches"],
                         "avg_y": r["touch_y_sum"] / r["touches"]})


def link_table(G, players_df, positions=None, near_yards=18.0):
    """
    Undirected link strengths with strong / medium / weak labels and 'underused'
    flags (players operating within `near_yards` of each other on average but
    with a weak link). `positions` (player, avg_x, avg_y) overrides players_df.
    """
    pos_src = positions if positions is not None else players_df
    pos = pos_src.drop_duplicates("player").set_index("player")[["avg_x", "avg_y"]]
    pairs = {}
    for u, v, d in G.edges(data=True):
        key = tuple(sorted((u, v)))
        rec = pairs.setdefault(key, {"a_to_b": 0, "b_to_a": 0})
        rec["a_to_b" if (u, v) == key else "b_to_a"] += d["weight"]
    rows = []
    for (a, b), r in pairs.items():
        dist = math.hypot(pos.loc[a, "avg_x"] - pos.loc[b, "avg_x"], pos.loc[a, "avg_y"] - pos.loc[b, "avg_y"]) \
            if a in pos.index and b in pos.index else np.nan
        rows.append({"player_a": a, "player_b": b, "a_to_b": r["a_to_b"], "b_to_a": r["b_to_a"],
                     "total": r["a_to_b"] + r["b_to_a"], "avg_position_distance": dist})
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    q1, q3 = df["total"].quantile(0.33), df["total"].quantile(0.75)
    df["strength"] = np.where(df["total"] >= q3, "strong", np.where(df["total"] <= q1, "weak", "medium"))
    # Underused: players positioned close together on average but with a weak link.
    df["underused"] = (df["avg_position_distance"] < near_yards) & (df["strength"] == "weak")
    return df.sort_values("total", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Structural removal simulation
# ---------------------------------------------------------------------------

def simulate_removal(G, player):
    before = team_metrics(G)
    H = G.copy()
    lost = int(G.in_degree(player, weight="weight") + G.out_degree(player, weight="weight"))
    H.remove_node(player)
    after = team_metrics(H)
    deltas = {k: after[k] - before[k] for k in before if k in after}
    pct = {k: (100 * deltas[k] / before[k]) if before[k] else 0.0 for k in deltas}
    # Same-pairs comparison: efficiency among the REMAINING players, with and
    # without the removed player available as a passing link.
    others = set(H)
    eff_before = weighted_global_efficiency(G, among=others)
    eff_after = weighted_global_efficiency(H)

    b_before = nx.betweenness_centrality(G, weight="distance", normalized=True)
    b_after = nx.betweenness_centrality(H, weight="distance", normalized=True)
    shift = sorted(((v, b_after[v] - b_before[v]) for v in H), key=lambda t: -t[1])
    isolated = [v for v in H if H.degree(v) == 0]
    weak_after = sorted(H, key=lambda v: H.in_degree(v, weight="weight") + H.out_degree(v, weight="weight"))[:3]
    return {
        "player": player,
        "lost_pass_volume": lost,
        "lost_share": lost / (2 * before["completed_passes"]) if before.get("completed_passes") else 0.0,
        "before": before,
        "after": after,
        "delta": deltas,
        "delta_pct": pct,
        "remaining_efficiency_before": eff_before,
        "remaining_efficiency_after": eff_after,
        "remaining_efficiency_drop_pct": 100 * (eff_before - eff_after) / eff_before if eff_before else 0.0,
        "new_hub_by_betweenness": max(b_after, key=b_after.get) if b_after else None,
        "betweenness_gainers": shift[:3],
        "isolated_players": isolated,
        "least_connected_after": weak_after,
    }


def removal_ranking(G):
    """
    Structural importance of every player: how much the OTHER players' passing
    efficiency drops when this player is removed, averaged over the same
    ordered pairs before and after. Never negative (removing a node can only
    lengthen paths). The earlier version compared the whole-team average before
    with the smaller team after, so removing a weakly connected player could
    look like an improvement simply because a poorly linked pair left the mean.
    """
    rows = []
    for v in G:
        H = G.copy()
        H.remove_node(v)
        before = weighted_global_efficiency(G, among=set(H))
        after = weighted_global_efficiency(H)
        rows.append({"player": v, "efficiency_drop_pct": 100 * (before - after) / before if before else 0.0})
    return pd.DataFrame(rows).sort_values("efficiency_drop_pct", ascending=False).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Evidence-grounded summary (extends passing_network.generate_tactical_summary)
# ---------------------------------------------------------------------------

def evidence_summary(passes, G, players_df, links):
    m = calculate_network_metrics(passes)  # existing function, unchanged
    tm = team_metrics(G)
    top_pr = players_df.sort_values("pagerank", ascending=False).iloc[0]
    lines = [
        f"{m['most_involved']} was the highest-volume passer with {m['most_involved_count']} completed passes.",
        f"Strongest route: {m['strongest_passer']} -> {m['strongest_receiver']} ({m['strongest_count']} completed passes).",
        f"{m['top_betweenness']} had the highest (unweighted) betweenness ({m['betweenness_score']:.3f}), "
        f"i.e. most often on shortest passing paths between team-mates.",
        f"{top_pr['player']} had the highest weighted PageRank ({top_pr['pagerank']:.3f}): the ball flowed to them "
        f"most often from other well-connected players.",
        f"Network density {tm['density']:.2f}; {tm['strength_centralization']:.0%} strength centralisation "
        f"(0 % = evenly shared, 100 % = everything through one player).",
    ]
    under = links[links["underused"]] if len(links) else links
    if len(under):
        r = under.iloc[0]
        lines.append(f"Underused connection: {r['player_a']} and {r['player_b']} operated ~{r['avg_position_distance']:.0f} yards "
                     f"apart on average but exchanged only {r['total']} completed passes.")
    lines.append("These statements describe measured passing structure only; they are not complete tactical explanations.")
    return lines
