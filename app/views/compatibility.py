import contextlib
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.models.compatibility.score import OBJECTIVE_WEIGHTS
from src.viz.pitch import ACCENT, BLUE, GOLD, MUTED, RED, pitch_figure, style_figure

AXES = ["creation", "progression", "threat", "runner_proxy", "retention", "defending"]
AXIS_LABEL = {"creation": "Creation", "progression": "Progression", "threat": "Threat",
              "runner_proxy": "Runner*", "retention": "Retention", "defending": "Defending"}
COMP_LABEL = {"comp_role_complementarity": "Role complementarity", "comp_observed_interaction": "Observed interaction",
              "comp_attacking_contribution": "Attacking contribution",
              "comp_defensive_complementarity": "Defensive complementarity", "comp_tactical_context": "Tactical context"}
OBJ_LABEL = {"balanced": "Balanced", "chance_creation": "Chance creation", "defensive_solidity": "Defensive solidity"}


def partner_view(comp, player):
    a = comp[comp["player_u"] == player].copy()
    a["partner"], a["partner_id"] = a["player_v"], a["player_v_id"]
    a["player_supplies"] = a["supply_direction"] == "u->v"
    b = comp[comp["player_v"] == player].copy()
    b["partner"], b["partner_id"] = b["player_u"], b["player_u_id"]
    b["player_supplies"] = b["supply_direction"] == "v->u"
    return pd.concat([a, b], ignore_index=True)


def render(ctx):
    st.subheader("Player Compatibility")
    ui.plain(ctx, "Similar players do similar jobs. Compatible players do DIFFERENT jobs that fit together — "
                  "e.g. a creator who plays through balls and a forward who keeps arriving in the box. This tab keeps "
                  "those two ideas apart, and shows what was actually observed separately from estimates for "
                  "pairs who have never played together.")
    sub = st.tabs(["Role-aware compatibility", "Similarity ≠ compatibility", "Passing-link GCN (baseline)", "Evaluation"])
    comp = da.compat("season_compatibility.csv")
    profiles = da.compat("season_role_profiles.csv")
    with sub[0]:
        role_aware(ctx, comp, profiles)
    with sub[1]:
        similarity_tab(ctx, comp, profiles)
    with sub[2]:
        gcn_baseline(ctx, profiles)
    with sub[3]:
        evaluation(ctx)


# ---------------------------------------------------------------------------
def role_aware(ctx, comp, profiles):
    ui.tags("rule", "gnn", "proxy")
    c1, c2, c3, c4 = st.columns([1.2, 1.4, 1.1, 1])
    team = c1.selectbox("Team", da.teams(), key="rc_team")
    tprof = profiles[profiles["team"] == team].sort_values("season_minutes", ascending=False)
    names = tprof["player"].tolist()
    regulars = tprof[tprof["season_minutes"] >= 900]
    default = regulars.sort_values("creation", ascending=False)["player"].iloc[0] if len(regulars) else names[0]
    player = c2.selectbox("Player", names, index=names.index(default), key=f"rc_player_{team}")
    objective = c3.selectbox("Tactical objective", list(OBJECTIVE_WEIGHTS), format_func=OBJ_LABEL.get, key="rc_obj")
    c4.markdown("<br>", unsafe_allow_html=True)
    c4.caption("Default player = the team's top creator (≥ 900 min).")

    tcomp = comp[comp["team"] == team]
    pv = partner_view(tcomp, player).sort_values(f"score_{objective}", ascending=False)
    obs, hyp = pv[pv["status"] == "observed"], pv[pv["status"] != "observed"]

    left, right = st.columns([1.45, 1])
    with left:
        st.markdown(f"**Observed partnerships of {player}** · objective: *{OBJ_LABEL[objective]}*")
        ui.tags("obs")
        table = obs[["partner", f"score_{objective}", *COMP_LABEL, "shared_minutes",
                     "obs_chance_combos_p90", "obs_progressive_between_p90", "obs_xg_chain_together_p90",
                     "obs_regains_together_p90", "obs_passes_between_p90", "rgcn_attack_prob", "rgcn_defence_prob",
                     "profile_similarity"]].rename(columns={
            f"score_{objective}": "Score", **COMP_LABEL, "shared_minutes": "Shared min",
            "obs_chance_combos_p90": "Chance combos /90", "obs_progressive_between_p90": "Progressive passes /90",
            "obs_xg_chain_together_p90": "Joint xG-chain /90", "obs_regains_together_p90": "Joint regains /90",
            "obs_passes_between_p90": "Passes /90 (context only)", "rgcn_attack_prob": "R-GCN attack",
            "rgcn_defence_prob": "R-GCN defence", "profile_similarity": "Similarity (≠ compat.)", "partner": "Partner"})
        pc = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
              for c in ["Score", *COMP_LABEL.values()]}
        st.dataframe(table, hide_index=True, height=360, column_config=pc)
        st.caption("Observed = ≥ 90 minutes on the pitch together; interaction metrics per 90 minutes together. "
                   "Pass volume is shown for context but is not part of the score. "
                   "*Runner = event-derived proxy: receptions of through balls / progressive passes / in the box "
                   "(where the ball arrived — no tracking data).")
        st.markdown(f"**Hypothetical pairings for {player}** (fewer than 90 shared minutes)")
        ui.tags("hyp")
        if len(hyp):
            htable = hyp[["partner", f"score_{objective}", "comp_role_complementarity", "comp_attacking_contribution",
                          "comp_defensive_complementarity", "comp_tactical_context", "shared_minutes",
                          "rgcn_attack_prob", "rgcn_defence_prob"]].rename(columns={
                f"score_{objective}": "Estimate", **COMP_LABEL, "shared_minutes": "Shared min", "partner": "Partner",
                "rgcn_attack_prob": "R-GCN attack", "rgcn_defence_prob": "R-GCN defence"})
            st.dataframe(htable, hide_index=True, column_config={
                c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                for c in ["Estimate", *[COMP_LABEL[k] for k in COMP_LABEL if k != "comp_observed_interaction"]]})
            st.caption("Profile-only estimates (no observed-interaction component). Lower confidence by construction; "
                       "not comparable one-to-one with observed scores.")
        else:
            st.caption("None — this player shared ≥ 90 minutes with every listed team-mate.")
    with right:
        if len(pv):
            partner = st.selectbox("Inspect pair with", obs["partner"].tolist() + hyp["partner"].tolist(),
                                   key=f"rc_partner_{player}")
            row = pv[pv["partner"] == partner].iloc[0]
            pair_inspector(ctx, player, partner, row, tprof, objective)

    st.markdown("#### Team compatibility matrix")
    names = tprof["player"].tolist()[:20]
    short = [n.split()[-1] for n in names]
    mat = np.full((len(names), len(names)), np.nan)
    hover = [["" for _ in names] for _ in names]
    idx = {n: i for i, n in enumerate(names)}
    for r in tcomp.itertuples():
        if r.player_u in idx and r.player_v in idx:
            i, j = idx[r.player_u], idx[r.player_v]
            val = getattr(r, f"score_{objective}")
            mat[i, j] = mat[j, i] = val
            hover[i][j] = hover[j][i] = f"{r.player_u} ↔ {r.player_v}<br>score {val:.2f}<br>{r.status}"
    fig = go.Figure(go.Heatmap(z=mat, x=short, y=short, colorscale="Viridis", zmin=0.3, zmax=0.8,
                               text=hover, hoverinfo="text", colorbar=dict(title="score")))
    fig.update_yaxes(autorange="reversed")
    st.plotly_chart(style_figure(fig, 520))
    ui.limitation("The compatibility score is an EXPLAINABLE EXPERIMENTAL index, not a validated ground truth. "
                  "Its weights are fixed a priori; on held-out matches it beats pass frequency for defensive "
                  "co-involvement but not reliably for attacking co-involvement (see Evaluation).")


def pair_inspector(ctx, player, partner, row, tprof, objective):
    pp = tprof.set_index("player")
    st.markdown(f"**{player} × {partner}**")
    ui.tags("obs" if row["status"] == "observed" else "hyp")
    fig = go.Figure()
    for name, color in [(player, ACCENT), (partner, GOLD)]:
        if name in pp.index:
            vals = [pp.loc[name, a] for a in AXES]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=[AXIS_LABEL[a] for a in AXES + AXES[:1]],
                                          fill="toself", name=name.split()[-1], line=dict(color=color), opacity=0.7))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor="#30363d"),
                                 angularaxis=dict(gridcolor="#30363d"), bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(style_figure(fig, 300))

    comps = {COMP_LABEL[c]: row[c] for c in COMP_LABEL}
    w = OBJECTIVE_WEIGHTS[objective]
    bar = go.Figure(go.Bar(
        x=[0 if pd.isna(v) else v for v in comps.values()], y=list(comps), orientation="h",
        marker_color=[MUTED if pd.isna(v) else ACCENT for v in comps.values()],
        text=["n/a (hypothetical)" if pd.isna(v) else f"{v:.2f} · w={w[k.replace('comp_', '')]:.2f}"
              for k, v in zip(COMP_LABEL, comps.values())], textposition="auto"))
    bar.update_xaxes(range=[0, 1])
    st.plotly_chart(style_figure(bar, 230))

    sup, rec = (player, partner) if row["player_supplies"] else (partner, player)
    lines = [f"<b>Score {row[f'score_{objective}']:.2f}</b> ({OBJ_LABEL[objective]}). "
             f"Supply → arrival direction: <b>{sup} → {rec}</b>."]
    if sup in pp.index and rec in pp.index:
        lines.append(f"{sup}: creation {pp.loc[sup, 'creation']:.0%}, progression {pp.loc[sup, 'progression']:.0%} pct · "
                     f"{rec}: runner proxy {pp.loc[rec, 'runner_proxy']:.0%}, threat {pp.loc[rec, 'threat']:.0%} pct.")
    lines.append(f"Role redundancy {row['redundancy']:.2f} (1 = identical profiles); average on-ball zones "
                 f"{row['zone_distance']:.0f} yd apart.")
    if row["status"] == "observed":
        lines.append(f"Observed over {row['shared_minutes']:.0f} shared minutes ({int(row['matches_together'])} matches): "
                     f"{row['obs_chance_combos_p90']:.2f} chance-creating combinations, "
                     f"{row['obs_progressive_between_p90']:.2f} progressive passes, "
                     f"{row['obs_xg_chain_together_p90']:.2f} joint xG-chain, {row['obs_regains_together_p90']:.2f} joint regains "
                     f"per 90 together · evidence reliability {row['evidence_reliability']:.0%}.")
    else:
        lines.append("Hypothetical: fewer than 90 shared minutes, so no observed-interaction evidence. "
                     "Estimate relies on role profiles and zones only.")
    lines.append(f"R-GCN (experimental) P(high joint chance involvement) {row['rgcn_attack_prob']:.2f} · "
                 f"P(high joint regains) {row['rgcn_defence_prob']:.2f} in a hypothetical full match together.")
    ui.evidence(lines)


# ---------------------------------------------------------------------------
def similarity_tab(ctx, comp, profiles):
    ui.tags("rule")
    c1, c2 = st.columns(2)
    team = c1.selectbox("Team", da.teams(), key="sim_team")
    tprof = profiles[profiles["team"] == team].sort_values("season_minutes", ascending=False)
    player = c2.selectbox("Player", tprof["player"].tolist(), key="sim_player")
    pv = partner_view(comp[comp["team"] == team], player)

    a, b = st.columns(2)
    with a:
        st.markdown("**Most SIMILAR team-mates** (profile cosine)")
        st.dataframe(pv.sort_values("profile_similarity", ascending=False).head(6)[
            ["partner", "profile_similarity", "score_balanced", "status"]].rename(columns={
                "partner": "Player", "profile_similarity": "Similarity", "score_balanced": "Compatibility"}),
            hide_index=True)
    with b:
        st.markdown("**Most COMPATIBLE team-mates** (balanced score)")
        st.dataframe(pv.sort_values("score_balanced", ascending=False).head(6)[
            ["partner", "score_balanced", "profile_similarity", "status"]].rename(columns={
                "partner": "Player", "score_balanced": "Compatibility", "profile_similarity": "Similarity"}),
            hide_index=True)
    fig = go.Figure(go.Scatter(
        x=pv["profile_similarity"], y=pv["score_balanced"], mode="markers+text",
        text=[p.split()[-1] for p in pv["partner"]], textposition="top center",
        marker=dict(size=11, color=[ACCENT if s == "observed" else RED for s in pv["status"]]),
        hovertemplate="%{text}<br>similarity %{x:.2f}<br>compatibility %{y:.2f}<extra></extra>"))
    corr = pv[["profile_similarity", "score_balanced"]].corr().iloc[0, 1] if len(pv) > 2 else float("nan")
    fig.update_layout(xaxis_title="Profile similarity (cosine)", yaxis_title="Compatibility score",
                      title=f"Similarity vs compatibility for {player} (r = {corr:.2f}) · green observed, red hypothetical")
    st.plotly_chart(style_figure(fig, 420))

    with st.expander("Cross-team similarity search (existing module: src/models/player_similarity.py)",
                     expanded=False):
        from src.models.player_similarity import build_similarity_matrix, find_similar_players, prepare_features
        pf = da.csv("player_features.csv").reset_index(drop=True)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = build_similarity_matrix(prepare_features(pf))
        target = st.selectbox("Player (82 players with ≥ 180 min, existing feature set)", pf["player"].tolist(), key="sim_x")
        with contextlib.redirect_stdout(io.StringIO()):
            res = find_similar_players(target, pf, sim, top_n=8)
        if res is not None:
            st.dataframe(res, hide_index=True)
        st.caption("Unchanged existing cosine-similarity model on per-90 features. Similarity answers 'who plays like X', "
                   "useful for replacements — not 'who fits with X'.")


# ---------------------------------------------------------------------------
def gcn_baseline(ctx, profiles):
    ui.tags("gnn", "obs")
    st.markdown("A 2-layer GCN (pure PyTorch) trained to predict **strong passing links** (≥ 3 completed passes "
                "between two team-mates in a match) on 68 team-match graphs. Kept as the passing-frequency baseline.")
    pairs, emb = da.gnn("t3", "season_pair_scores.csv"), da.gnn("t3", "season_embeddings.csv")
    c1, c2 = st.columns(2)
    team = c1.selectbox("Team", da.teams(), key="gcn_team")
    te = emb[emb["team"] == team]
    player = c2.selectbox("Player", te.sort_values("season_minutes", ascending=False)["player"].tolist(), key="gcn_player")
    tp = pairs[pairs["team"] == team]

    a, b = st.columns([1, 1.1])
    with a:
        colors = {"GK": GOLD, "DEF": BLUE, "MID": ACCENT, "ATT": RED}
        fig = go.Figure()
        for g, df in te.groupby("group"):
            fig.add_trace(go.Scatter(x=df["pca_x"], y=df["pca_y"], mode="markers+text", name=g,
                                     text=[n.split()[-1] for n in df["player"]], textposition="top center",
                                     marker=dict(size=[16 if n == player else 10 for n in df["player"]],
                                                 color=colors.get(g, MUTED)),
                                     hovertemplate="%{text}<extra>" + g + "</extra>"))
        fig.update_layout(title="GCN player embeddings (PCA of 32-d, 5-seed mean)", xaxis_title="PC1", yaxis_title="PC2")
        st.plotly_chart(style_figure(fig, 430))
    with b:
        rel = pd.concat([tp[tp["player_u"] == player].rename(columns={"player_v": "partner"}),
                         tp[tp["player_v"] == player].rename(columns={"player_u": "partner"})])
        rel = rel.sort_values("gcn_strong_link_prob", ascending=False)
        st.markdown(f"**Top related players for {player}** (GCN strong-link probability)")
        st.dataframe(rel[["partner", "gcn_strong_link_prob", "passes_per_match_together", "matches_together", "status"]]
                     .rename(columns={"partner": "Partner", "gcn_strong_link_prob": "P(strong link)",
                                      "passes_per_match_together": "Passes / match together",
                                      "matches_together": "Matches together", "status": "Status"}),
                     hide_index=True, height=380,
                     column_config={"P(strong link)": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})

    prof = profiles[profiles["team"] == team].set_index("player")
    fig = pitch_figure(height=480, title="Predicted strong passing links (P ≥ 0.6) at average on-ball positions")
    strong = tp[tp["gcn_strong_link_prob"] >= 0.6]
    for r in strong.itertuples():
        if r.player_u in prof.index and r.player_v in prof.index:
            hl = player in (r.player_u, r.player_v)
            fig.add_trace(go.Scatter(x=[prof.loc[r.player_u, "avg_x"], prof.loc[r.player_v, "avg_x"]],
                                     y=[prof.loc[r.player_u, "avg_y"], prof.loc[r.player_v, "avg_y"]], mode="lines",
                                     line=dict(color=GOLD if hl else "rgba(61,220,151,0.35)", width=1 + 5 * r.gcn_strong_link_prob),
                                     hoverinfo="text", text=f"{r.player_u} ↔ {r.player_v}: {r.gcn_strong_link_prob:.2f}",
                                     showlegend=False))
    shown = prof.loc[[p for p in te["player"] if p in prof.index]]
    fig.add_trace(go.Scatter(x=shown["avg_x"], y=shown["avg_y"], mode="markers+text",
                             text=[n.split()[-1] for n in shown.index], textposition="bottom center",
                             textfont=dict(color="#fff", size=10),
                             marker=dict(size=13, color=[GOLD if n == player else ACCENT for n in shown.index]),
                             hovertext=shown.index, hoverinfo="text", showlegend=False))
    st.plotly_chart(fig)
    ui.limitation("This model measures how likely two players are to pass to each other often. It is NOT a "
                  "compatibility measure: high-volume passers (e.g. centre-backs and a deep playmaker) dominate it, "
                  "while low-volume, high-value partnerships are under-rated. Scores for 'never played together' "
                  "pairs are extrapolations.")


# ---------------------------------------------------------------------------
def evaluation(ctx):
    st.markdown("#### A) Passing-link GCN — within-match strong-link completion")
    st.caption("Hidden pairs are predicted from the other pairs' passes in the SAME match (graph completion). "
               "This is not a pre-match forecast: the only pre-match baseline here is historical_pair_rate.")
    ui.tags("gnn")
    for tag, label in [("t3", "≥ 3 completed passes (primary)"), ("t1", "≥ 1 completed pass")]:
        m = da.gnn(tag, "metrics.json")
        if not m:
            continue
        rows = []
        for name, r in m["results"].items():
            rows.append({"Model": name, "ROC-AUC": r["roc_auc"]["mean"], "± (seeds)": r["roc_auc"]["std"],
                         "Avg precision": r["average_precision"]["mean"],
                         "Spearman vs passes": r["spearman_vs_passes"]["mean"]})
        st.markdown(f"**Target: {label}** · test pairs {m['split']['test_pairs']} "
                    f"(positive rate {m['split']['test_positive_rate']:.2f}) · chronological match split "
                    f"{m['split']['train_graphs']}/{m['split']['val_graphs']}/{m['split']['test_graphs']} graphs · "
                    f"variant `{m['variant']}` selected on validation")
        st.dataframe(pd.DataFrame(rows).sort_values("ROC-AUC", ascending=False), hide_index=True,
                     column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                    ["ROC-AUC", "± (seeds)", "Avg precision", "Spearman vs passes"]})
        if tag == "t3" and m.get("variant_selection_val_auc"):
            sel = m["variant_selection_val_auc"]
            st.caption("Validation AUC by variant: " + " · ".join(f"{k} {v:.3f}" for k, v in sel.items()))
    hist = da.gnn("t3", "training_history.csv")
    if hist is not None:
        fig = go.Figure()
        for (model, seed), h in hist.groupby(["model", "seed"]):
            dash = "solid" if model == "gcn" else "dot"
            fig.add_scatter(x=h["epoch"], y=h["train_loss"], mode="lines", line=dict(color=BLUE, dash=dash, width=1),
                            name=f"{model} train", legendgroup=f"{model}t", showlegend=bool(seed == 42))
            fig.add_scatter(x=h["epoch"], y=h["val_loss"], mode="lines", line=dict(color=GOLD, dash=dash, width=1),
                            name=f"{model} val", legendgroup=f"{model}v", showlegend=bool(seed == 42))
        fig.update_layout(title="GCN training / validation loss (5 seeds; dotted = no message passing)",
                          xaxis_title="epoch", yaxis_title="BCE")
        st.plotly_chart(style_figure(fig, 330))
    ui.evidence(["Plain GCN over-smoothed on these dense graphs (validation AUC 0.79); a residual skip and explicit "
                 "degree features fixed it. Message passing adds only a small gain over the identical network without "
                 "it, and a logistic regression with topology features is on par — reported as found."])

    st.markdown("#### B) Role-aware compatibility — rolling pre-match forecast of held-out joint involvement")
    ui.tags("gnn", "rule", "proxy")
    cm, bs = da.compat("metrics.json"), da.compat("bootstrap_ci.json")
    if cm and bs:
        thr = cm["thresholds_training_median"]
        st.caption(f"Inputs from matches strictly before each target match. Test: {cm['split']['test']['graphs']} "
                   f"target graphs, {cm['split']['test']['pairs']} pairs (shared ≥ 30 min). Labels = above training "
                   f"median: joint xG-chain ≥ {thr['attack']:.2f}/90, joint regains ≥ {thr['defence']:.2f}/90. "
                   f"95 % CIs resample whole target graphs.")
        for target, title in [("attack", "Attacking co-involvement (joint xG-chain)"),
                              ("defence", "Defensive co-involvement (joint open-play regains)")]:
            rows = []
            for name, r in bs[target].items():
                full = cm["results"][target].get(name, {})
                rows.append({"Method": name, "ROC-AUC": r["auc"], "95% CI": ui.fmt_ci(r["auc_ci95"]),
                             "Δ vs pass frequency (95% CI)": ui.fmt_ci(r["diff_vs_pass_frequency_ci95"]),
                             "Spearman": full.get("all", {}).get("spearman"),
                             "AUC observed pairs": full.get("observed", {}).get("roc_auc"),
                             "AUC hypothetical pairs": full.get("hypothetical", {}).get("roc_auc")})
            st.markdown(f"**{title}**")
            st.dataframe(pd.DataFrame(rows), hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                        ["ROC-AUC", "Spearman", "AUC observed pairs", "AUC hypothetical pairs"]})
        ui.evidence([
            "<b>Defensive co-involvement:</b> the explainable score is reliably better than pass frequency "
            "(CI of the difference excludes 0), as are pair history and the tabular logistic regression.",
            "<b>Attacking co-involvement:</b> the relational GNN has the highest pooled point estimate, but no "
            "method is reliably better than pass frequency, and the pooled numbers are inflated by team identity "
            "(see the within-team table below). 'Hypothetical' pairs here are mostly opponent teammates with "
            "thin history, not players who never played together.",
            "<b>Role complementarity alone</b> is weakly predictive; it is kept for explanation, not prediction.",
        ])
    strat = da.compat("stratified_metrics.json")
    if strat:
        st.markdown("**Within-team evaluation** — pairs ranked inside each target graph (same team, same match)")
        att, dfn = strat["targets"]["attack"], strat["targets"]["defence"]
        st.caption(f"Leverkusen pairs are positive more often than opponent pairs on the attacking label "
                   f"({att['positive_rate']['primary_team']:.2f} vs {att['positive_rate']['opponents']:.2f}), so a flag "
                   f"that only says 'Leverkusen pair' scores pooled AUC {att['team_indicator_auc']:.3f} (attack) / "
                   f"{dfn['team_indicator_auc']:.3f} (defence). Mean per-graph AUC removes that shortcut. "
                   f"Individual volume = product of the two players' own involvement rates.")
        for target, title in [("attack", "Attacking co-involvement"), ("defence", "Defensive co-involvement")]:
            rows = [{"Method": name, "Within-team AUC": r["within_graph_auc"],
                     "95% CI": ui.fmt_ci(r["within_graph_auc_ci95"]),
                     "Δ vs individual volume (95% CI)": ui.fmt_ci(r["within_graph_diff_vs_individual_volume_ci95"]),
                     "Pooled AUC": r["pooled_auc"], "Leverkusen only": r["primary_team_only_auc"],
                     "Opponents only": r["opponents_only_auc"]}
                    for name, r in strat["targets"][target]["methods"].items()]
            st.markdown(f"*{title}*")
            st.dataframe(pd.DataFrame(rows).sort_values("Within-team AUC", ascending=False), hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                        ["Within-team AUC", "Pooled AUC", "Leverkusen only", "Opponents only"]})
        ui.evidence([
            "<b>Attack:</b> within teams, no method beats individual volume (every Δ interval contains 0): "
            "joint chance involvement is mostly explained by how involved each player is.",
            "<b>Defence:</b> the explainable score, logistic regression, MLP and R-GCN all beat individual volume "
            "within teams (Δ intervals exclude 0) — the one compatibility signal that survives this test.",
            "<b>Message passing</b> adds nothing measurable: the MLP without it matches or beats the R-GCN.",
        ])
    ui.limitation("12 test graphs from 6 matches of one season. These results justify an explainable, "
                  "experimental score — not claims of measured 'chemistry'.")
