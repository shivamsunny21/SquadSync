import contextlib
import io

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.models.compatibility.score import OBJECTIVE_WEIGHTS
from src.viz.pitch import AQUA, BLUE, GRID, INK, INK2, MUTED, ORANGE, SEQ, YELLOW, pitch_figure, rgba, style_figure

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
    ui.page_header("Player compatibility", "Which team-mates fit together — and how sure can we be? Similarity (same "
                   "job) is kept apart from compatibility (different jobs that fit), observed partnerships from "
                   "estimates.", ui.context(ctx), ("rule", "gnn", "proxy"))
    ui.plain(ctx, "Similar players do similar jobs. Compatible players do DIFFERENT jobs that fit together — "
                  "e.g. a creator who plays through balls and a forward who keeps arriving in the box. This page keeps "
                  "those two ideas apart, and shows what was actually observed separately from estimates for "
                  "pairs who have never played together.")
    sub = st.tabs([":material/handshake: Partners", ":material/compare: Similar ≠ compatible",
                   ":material/join_inner: Pair synergy", ":material/hub: Passing-link GCN",
                   ":material/fact_check: Model evidence"])
    comp = da.compat("season_compatibility.csv")
    profiles = da.compat("season_role_profiles.csv")
    team = ui.focus_team(ctx)
    with sub[0]:
        role_aware(ctx, comp, profiles, team)
    with sub[1]:
        similarity_tab(ctx, comp, profiles, team)
    with sub[2]:
        synergy_tab(ctx, team)
    with sub[3]:
        gcn_baseline(ctx, profiles, team)
    with sub[4]:
        evaluation(ctx)


# ---------------------------------------------------------------------------
def role_aware(ctx, comp, profiles, team):
    tprof = profiles[profiles["team"] == team].sort_values("season_minutes", ascending=False)
    if tprof.empty:
        st.info(f"No season profiles for {team}.")
        return
    names = tprof["player"].tolist()
    regulars = tprof[tprof["season_minutes"] >= 900]
    default = regulars.sort_values("creation", ascending=False)["player"].iloc[0] if len(regulars) else names[0]
    with ui.toolbar("rc"):
        c1, c2, c3 = st.columns([1.5, 1.1, 1.3])
        player = ui.pick_player(c1, names, default, key=f"rc_player_{team}",
                                help="Default: the team's top creator (≥ 900 min). Shared with Player profile.")
        objective = c2.selectbox("Tactical objective", list(OBJECTIVE_WEIGHTS), format_func=OBJ_LABEL.get,
                                 key="rc_obj", help="Changes the weights of the five score components.")
        c3.markdown('<p class="ss-side-label">Evidence types</p>' + ui.tag_html("obs") + ui.tag_html("hyp"),
                    unsafe_allow_html=True)

    tcomp = comp[comp["team"] == team]
    score = f"score_{objective}"
    pv = partner_view(tcomp, player).sort_values(score, ascending=False)
    obs, hyp = pv[pv["status"] == "observed"], pv[pv["status"] != "observed"]

    items = []
    if len(obs):
        o = obs.iloc[0]
        items.append(("Best observed partner", ui.esc(o["partner"]),
                      f"Score {o[score]:.2f} ({OBJ_LABEL[objective].lower()}) over {o['shared_minutes']:.0f} shared "
                      "minutes"))
    if len(hyp):
        h = hyp.iloc[0]
        items.append(("Most promising untested pairing", ui.esc(h["partner"]),
                      f"Estimate {h[score]:.2f} from profiles only — fewer than 90 shared minutes"))
    top = tcomp[tcomp["status"] == "observed"].sort_values(score, ascending=False)
    if len(top):
        t0 = top.iloc[0]
        items.append((f"Top pair in {da.short(team)}", f"{ui.esc(t0['player_u'].split()[-1])} + "
                      f"{ui.esc(t0['player_v'].split()[-1])}",
                      f"Score {t0[score]:.2f} over {t0['shared_minutes']:.0f} shared minutes"))
    ui.takeaways(items)

    left, right = st.columns([1.45, 1])
    with left:
        with ui.panel(f"Observed partnerships of {ui.esc(player)}",
                      "≥ 90 minutes on the pitch together; interaction metrics per 90 minutes together. Pass volume "
                      "is context only (not part of the score). *Runner = event-derived proxy.", key="rc_obs"):
            table = obs[["partner", score, *COMP_LABEL, "shared_minutes",
                         "obs_chance_combos_p90", "obs_progressive_between_p90", "obs_xg_chain_together_p90",
                         "obs_regains_together_p90", "obs_passes_between_p90", "rgcn_attack_prob", "rgcn_defence_prob",
                         "profile_similarity"]].rename(columns={
                score: "Score", **COMP_LABEL, "shared_minutes": "Shared min",
                "obs_chance_combos_p90": "Chance combos /90", "obs_progressive_between_p90": "Progressive passes /90",
                "obs_xg_chain_together_p90": "Joint xG-chain /90", "obs_regains_together_p90": "Joint regains /90",
                "obs_passes_between_p90": "Passes /90 (context only)", "rgcn_attack_prob": "R-GCN attack",
                "rgcn_defence_prob": "R-GCN defence", "profile_similarity": "Similarity (≠ compat.)", "partner": "Partner"})
            pc = {c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                  for c in ["Score", *COMP_LABEL.values()]}
            st.dataframe(table, hide_index=True, height=360, column_config=pc)
        with ui.panel(f"Hypothetical pairings for {ui.esc(player)}",
                      "Fewer than 90 shared minutes: profile-only estimates with no observed-interaction component. "
                      "Lower confidence by construction; not comparable one-to-one with observed scores.", key="rc_hyp"):
            if len(hyp):
                htable = hyp[["partner", score, "comp_role_complementarity", "comp_attacking_contribution",
                              "comp_defensive_complementarity", "comp_tactical_context", "shared_minutes",
                              "rgcn_attack_prob", "rgcn_defence_prob"]].rename(columns={
                    score: "Estimate", **COMP_LABEL, "shared_minutes": "Shared min", "partner": "Partner",
                    "rgcn_attack_prob": "R-GCN attack", "rgcn_defence_prob": "R-GCN defence"})
                st.dataframe(htable, hide_index=True, column_config={
                    c: st.column_config.ProgressColumn(c, min_value=0, max_value=1, format="%.2f")
                    for c in ["Estimate", *[COMP_LABEL[k] for k in COMP_LABEL if k != "comp_observed_interaction"]]})
            else:
                st.caption("None — this player shared ≥ 90 minutes with every listed team-mate.")
    with right:
        with ui.panel("Inspect a pair", "Role profiles, score components and the evidence behind the score.",
                      key="rc_inspect"):
            if len(pv):
                partner = st.selectbox("Pair with", obs["partner"].tolist() + hyp["partner"].tolist(),
                                       key=f"rc_partner_{player}")
                row = pv[pv["partner"] == partner].iloc[0]
                pair_inspector(ctx, player, partner, row, tprof, objective)

    names = tprof["player"].tolist()[:20]
    with ui.panel("Who fits with whom across the squad",
                  f"{OBJ_LABEL[objective]} score for the {len(names)} most-used players; darker = better fit. Hover a "
                  "cell for the pair and whether it was observed or estimated.", key="rc_matrix"):
        short = [n.split()[-1] for n in names]
        mat = np.full((len(names), len(names)), np.nan)
        hover = [["" for _ in names] for _ in names]
        idx = {n: i for i, n in enumerate(names)}
        for r in tcomp.itertuples():
            if r.player_u in idx and r.player_v in idx:
                i, j = idx[r.player_u], idx[r.player_v]
                val = getattr(r, score)
                mat[i, j] = mat[j, i] = val
                hover[i][j] = hover[j][i] = f"{r.player_u} ↔ {r.player_v}<br>score {val:.2f}<br>{r.status}"
        fig = go.Figure(go.Heatmap(z=mat, x=short, y=short, colorscale=SEQ, zmin=0.3, zmax=0.8, xgap=2, ygap=2,
                                   text=hover, hoverinfo="text", colorbar=dict(title="score", tickfont=dict(color=INK2))))
        fig.update_yaxes(autorange="reversed")
        st.plotly_chart(style_figure(fig, 520))
    ui.limitation("The compatibility score is an EXPLAINABLE EXPERIMENTAL index, not a validated ground truth. "
                  "Its weights are fixed a priori. " + _score_vs_volume_sentence())


def pair_inspector(ctx, player, partner, row, tprof, objective):
    pp = tprof.set_index("player")
    st.markdown(f"**{player} × {partner}** " + ui.tag_html("obs" if row["status"] == "observed" else "hyp"),
                unsafe_allow_html=True)
    fig = go.Figure()
    for name, color in [(player, BLUE), (partner, ORANGE)]:
        if name in pp.index:
            vals = [pp.loc[name, a] for a in AXES]
            fig.add_trace(go.Scatterpolar(r=vals + vals[:1], theta=[AXIS_LABEL[a] for a in AXES + AXES[:1]],
                                          fill="toself", fillcolor=rgba(color, 0.15), name=name.split()[-1],
                                          line=dict(color=color, width=2)))
    fig.update_layout(polar=dict(radialaxis=dict(range=[0, 1], tickformat=".0%", gridcolor=GRID, showline=False,
                                                 angle=30, tickangle=30, tickvals=[0.25, 0.5, 0.75],
                                                 tickfont=dict(color=INK2, size=9)),
                                 angularaxis=dict(gridcolor=GRID), bgcolor="rgba(0,0,0,0)"))
    st.plotly_chart(style_figure(fig, 320))

    comps = {COMP_LABEL[c]: row[c] for c in COMP_LABEL}
    w = OBJECTIVE_WEIGHTS[objective]
    bar = go.Figure(go.Bar(
        x=[0 if pd.isna(v) else v for v in comps.values()], y=list(comps), orientation="h",
        marker_color=[MUTED if pd.isna(v) else BLUE for v in comps.values()], width=0.55, marker_line_width=0,
        text=["n/a (hypothetical)" if pd.isna(v) else f"{v:.2f} · w={w[k.replace('comp_', '')]:.2f}"
              for k, v in zip(COMP_LABEL, comps.values())], textposition="auto"))
    bar.update_xaxes(range=[0, 1])
    bar.update_yaxes(autorange="reversed")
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
def similarity_tab(ctx, comp, profiles, team):
    tprof = profiles[profiles["team"] == team].sort_values("season_minutes", ascending=False)
    if tprof.empty:
        return
    names = tprof["player"].tolist()
    with ui.toolbar("sim"):
        player = ui.pick_player(st, names, names[0], key=f"sim_player_{team}")
    pv = partner_view(comp[comp["team"] == team], player)
    corr = pv[["profile_similarity", "score_balanced"]].corr().iloc[0, 1] if len(pv) > 2 else float("nan")

    a, b = st.columns(2)
    with a:
        with ui.panel("Most SIMILAR team-mates", "Profile cosine: who does the same job.", key="sim_similar"):
            st.dataframe(pv.sort_values("profile_similarity", ascending=False).head(6)[
                ["partner", "profile_similarity", "score_balanced", "status"]].rename(columns={
                    "partner": "Player", "profile_similarity": "Similarity", "score_balanced": "Compatibility",
                    "status": "Status"}), hide_index=True,
                column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("Similarity", "Compatibility")})
    with b:
        with ui.panel("Most COMPATIBLE team-mates", "Balanced score: who does a different job that fits.",
                      key="sim_compatible"):
            st.dataframe(pv.sort_values("score_balanced", ascending=False).head(6)[
                ["partner", "score_balanced", "profile_similarity", "status"]].rename(columns={
                    "partner": "Player", "score_balanced": "Compatibility", "profile_similarity": "Similarity",
                    "status": "Status"}), hide_index=True,
                column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ("Similarity", "Compatibility")})
    rel = ("barely related" if abs(corr) < 0.3 else "moderately related" if abs(corr) < 0.6 else "closely related")
    with ui.panel(f"For {ui.esc(player)}, similarity and compatibility are {rel} (r = {corr:.2f})",
                  "Each point is a team-mate: ● observed pair, ◆ hypothetical pair.", key="sim_scatter"):
        fig = go.Figure(go.Scatter(
            x=pv["profile_similarity"], y=pv["score_balanced"], mode="markers+text",
            text=[p.split()[-1] for p in pv["partner"]], textposition="top center", textfont=dict(color=INK2, size=11),
            marker=dict(size=11, color=[BLUE if s == "observed" else ORANGE for s in pv["status"]],
                        symbol=["circle" if s == "observed" else "diamond" for s in pv["status"]]),
            hovertemplate="%{text}<br>similarity %{x:.2f}<br>compatibility %{y:.2f}<extra></extra>"))
        fig.update_layout(xaxis_title="Profile similarity (cosine)", yaxis_title="Compatibility score")
        st.plotly_chart(style_figure(fig, 420))

    with ui.details("Cross-team similarity search (existing module: src/models/player_similarity.py)",
                    icon=":material/travel_explore:"):
        from src.models.player_similarity import build_similarity_matrix, find_similar_players, prepare_features
        pf = da.csv("player_features.csv").reset_index(drop=True)
        with contextlib.redirect_stdout(io.StringIO()):
            sim = build_similarity_matrix(prepare_features(pf))
        target = st.selectbox(f"Player ({len(pf)} players with ≥ 180 min, existing feature set)", pf["player"].tolist(),
                              key="sim_x")
        with contextlib.redirect_stdout(io.StringIO()):
            res = find_similar_players(target, pf, sim, top_n=8)
        if res is not None:
            st.dataframe(res, hide_index=True)
        st.caption("Unchanged existing cosine-similarity model on per-90 features. Similarity answers 'who plays like X', "
                   "useful for replacements — not 'who fits with X'.")


# ---------------------------------------------------------------------------
def gcn_baseline(ctx, profiles, team):
    m3 = da.gnn("t3", "metrics.json")
    n_graphs = sum(m3["split"][k] for k in ("train_graphs", "val_graphs", "test_graphs")) if m3 else "the"
    pairs, emb = da.gnn("t3", "season_pair_scores.csv"), da.gnn("t3", "season_embeddings.csv")
    te = emb[emb["team"] == team]
    if te.empty:
        st.info(f"No GCN embeddings for {team}.")
        return
    with ui.toolbar("gcn"):
        c1, c2 = st.columns([1.2, 1.6])
        names = te.sort_values("season_minutes", ascending=False)["player"].tolist()
        player = ui.pick_player(c1, names, names[0], key=f"gcn_player_{team}")
        c2.markdown(f'<p class="ss-side-label">What this model is</p>A 2-layer GCN (pure PyTorch) that predicts '
                    f'<b>strong passing links</b> (≥ 3 completed passes in a match) on {n_graphs} team-match graphs — '
                    'the passing-frequency baseline. ' + ui.tag_html("gnn"), unsafe_allow_html=True)
    tp = pairs[pairs["team"] == team]
    rel = pd.concat([tp[tp["player_u"] == player].rename(columns={"player_v": "partner"}),
                     tp[tp["player_v"] == player].rename(columns={"player_u": "partner"})])
    rel = rel.sort_values("gcn_strong_link_prob", ascending=False)

    a, b = st.columns([1, 1.1])
    with a:
        with ui.panel("Player embeddings learned by the GCN", "PCA of the 32-dimensional embeddings (5-seed mean); "
                      "players close together play similar passing roles.", key="gcn_emb"):
            colors = {"GK": YELLOW, "DEF": BLUE, "MID": AQUA, "ATT": ORANGE}
            symbols = {"GK": "square", "DEF": "circle", "MID": "diamond", "ATT": "triangle-up"}
            fig = go.Figure()
            for g, df in te.groupby("group"):
                fig.add_trace(go.Scatter(x=df["pca_x"], y=df["pca_y"], mode="markers+text", name=g,
                                         text=[n.split()[-1] for n in df["player"]], textposition="top center",
                                         textfont=dict(color=INK2, size=10),
                                         marker=dict(size=[16 if n == player else 10 for n in df["player"]],
                                                     color=colors.get(g, MUTED), symbol=symbols.get(g, "circle")),
                                         hovertemplate="%{text}<extra>" + g + "</extra>"))
            fig.update_layout(xaxis_title="PC1", yaxis_title="PC2")
            st.plotly_chart(style_figure(fig, 430))
    with b:
        top = rel.iloc[0]["partner"] if len(rel) else "—"
        with ui.panel(f"Most likely passing partner of {ui.esc(player)}: {ui.esc(top)}",
                      "GCN probability of a strong passing link in a match together.", key="gcn_rel"):
            st.dataframe(rel[["partner", "gcn_strong_link_prob", "passes_per_match_together", "matches_together", "status"]]
                         .rename(columns={"partner": "Partner", "gcn_strong_link_prob": "P(strong link)",
                                          "passes_per_match_together": "Passes / match together",
                                          "matches_together": "Matches together", "status": "Status"}),
                         hide_index=True, height=380,
                         column_config={"P(strong link)": st.column_config.ProgressColumn(min_value=0, max_value=1,
                                                                                         format="%.2f")})

    prof = profiles[profiles["team"] == team].set_index("player")
    strong = tp[tp["gcn_strong_link_prob"] >= 0.6]
    with ui.panel(f"{len(strong)} predicted strong passing links (P ≥ 0.6)",
                  f"Drawn between average on-ball positions; links of {ui.esc(player)} in orange.", key="gcn_pitch"):
        fig = pitch_figure(height=480)
        for r in strong.itertuples():
            if r.player_u in prof.index and r.player_v in prof.index:
                hl = player in (r.player_u, r.player_v)
                fig.add_trace(go.Scatter(x=[prof.loc[r.player_u, "avg_x"], prof.loc[r.player_v, "avg_x"]],
                                         y=[prof.loc[r.player_u, "avg_y"], prof.loc[r.player_v, "avg_y"]], mode="lines",
                                         line=dict(color=ORANGE if hl else rgba("#cfe3f7", 0.3),
                                                   width=1 + 5 * r.gcn_strong_link_prob),
                                         hoverinfo="text",
                                         text=f"{r.player_u} ↔ {r.player_v}: {r.gcn_strong_link_prob:.2f}",
                                         showlegend=False))
        shown = prof.loc[[p for p in te["player"] if p in prof.index]]
        fig.add_trace(go.Scatter(x=shown["avg_x"], y=shown["avg_y"], mode="markers+text",
                                 text=[n.split()[-1] for n in shown.index], textposition="bottom center",
                                 textfont=dict(color=INK, size=10),
                                 marker=dict(size=13, color=[ORANGE if n == player else BLUE for n in shown.index]),
                                 hovertext=shown.index, hoverinfo="text", showlegend=False))
        st.plotly_chart(fig)
    ui.limitation("This model measures how likely two players are to pass to each other often. It is NOT a "
                  "compatibility measure: high-volume passers (e.g. centre-backs and a deep playmaker) dominate it, "
                  "while low-volume, high-value partnerships are under-rated. Scores for 'never played together' "
                  "pairs are extrapolations.")


# ---------------------------------------------------------------------------
def evaluation(ctx):
    strat = da.compat("stratified_metrics.json")
    if strat:
        items = []
        for target in ("attack", "defence"):
            m = strat["targets"][target]["methods"]
            rg, vol = m.get(f"rgcn_{target}"), m.get(f"individual_volume_{target}")
            if rg and vol:
                items.append((f"{target.title()} · within team", f"R-GCN {rg['within_graph_auc']:.3f} vs volume "
                              f"{vol['within_graph_auc']:.3f}",
                              ui.verdict_html(ui.verdict(rg["within_graph_diff_vs_individual_volume_ci95"]))
                              + " on later matches (95 % CI of the difference)"))
        mp = [(strat["targets"][t]["methods"].get(f"rgcn_{t}"),
               strat["targets"][t]["methods"].get(f"mlp_no_message_passing_{t}")) for t in ("attack", "defence")]
        if all(a and b for a, b in mp):
            gain = any(a["within_graph_auc"] > b["within_graph_auc"] + 0.01 for a, b in mp)
            items.append(("Message passing", "Small gain" if gain else "No measurable gain",
                          "R-GCN vs the same network without message passing, both targets"))
        ui.takeaways(items, title="Key findings · model evidence")

    with ui.panel("A) Passing-link GCN — within-match strong-link completion",
                  "Hidden pairs are predicted from the other pairs' passes in the SAME match (graph completion). Not a "
                  "pre-match forecast: the only pre-match baseline here is historical_pair_rate. " + ui.tag_html("gnn"),
                  key="ev_gcn"):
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
                fig.add_scatter(x=h["epoch"], y=h["val_loss"], mode="lines", line=dict(color=ORANGE, dash=dash, width=1),
                                name=f"{model} val", legendgroup=f"{model}v", showlegend=bool(seed == 42))
            fig.update_layout(xaxis_title="epoch", yaxis_title="BCE")
            st.caption("Training / validation loss, 5 seeds; dotted = no message passing.")
            st.plotly_chart(style_figure(fig, 330))
        ui.evidence(_gcn_findings())

    with ui.panel("B) Role-aware compatibility — rolling pre-match forecast of held-out joint involvement",
                  "Inputs from matches strictly before each target match. " + ui.tag_html("gnn") + ui.tag_html("rule")
                  + ui.tag_html("proxy"), key="ev_compat"):
        cm, bs = da.compat("metrics.json"), da.compat("bootstrap_ci.json")
        if cm and bs:
            thr = cm["thresholds_training_median"]
            st.caption(f"Test: {cm['split']['test']['graphs']} target graphs, {cm['split']['test']['pairs']} pairs "
                       f"(shared ≥ 30 min). Labels = above training median: joint xG-chain ≥ {thr['attack']:.2f}/90, "
                       f"joint regains ≥ {thr['defence']:.2f}/90. 95 % CIs resample whole target graphs.")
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
            ui.evidence(_pooled_findings(bs))

    if strat:
        att, dfn = strat["targets"]["attack"], strat["targets"]["defence"]
        with ui.panel("C) Within-team evaluation — pairs ranked inside each target graph (same team, same match)",
                      f"Positive rate on the attacking label: {da.PRIMARY_TEAM} pairs "
                      f"{att['positive_rate']['primary_team']:.2f} vs other teams {att['positive_rate']['opponents']:.2f}. "
                      f"A flag that only says '{da.PRIMARY_TEAM} pair' scores pooled AUC {att['team_indicator_auc']:.3f} "
                      f"(attack) / {dfn['team_indicator_auc']:.3f} (defence) — 0.5 means team identity is no shortcut. "
                      "Individual volume = product of the two players' own involvement rates.", key="ev_within"):
            for target, title in [("attack", "Attacking co-involvement"), ("defence", "Defensive co-involvement")]:
                rows = [{"Method": name, "Within-team AUC": r["within_graph_auc"],
                         "95% CI": ui.fmt_ci(r["within_graph_auc_ci95"]),
                         "Δ vs individual volume (95% CI)": ui.fmt_ci(r["within_graph_diff_vs_individual_volume_ci95"]),
                         "Pooled AUC": r["pooled_auc"], f"{da.PRIMARY_TEAM} only": r["primary_team_only_auc"],
                         "Other teams only": r["opponents_only_auc"]}
                        for name, r in strat["targets"][target]["methods"].items()]
                st.markdown(f"**{title}**")
                st.dataframe(pd.DataFrame(rows).sort_values("Within-team AUC", ascending=False), hide_index=True,
                             column_config={c: st.column_config.NumberColumn(format="%.3f") for c in
                                            ["Within-team AUC", "Pooled AUC", f"{da.PRIMARY_TEAM} only",
                                             "Other teams only"]})
            ui.evidence(_within_findings(strat))
    cm = da.compat("metrics.json")
    if cm:
        n_g = cm["split"]["test"]["graphs"]
        ui.limitation(f"{n_g} test graphs ({n_g // 2} matches) of one season. These results justify an explainable, "
                      "experimental score — not claims of measured 'chemistry'.")


# ---------------------------------------------------------------------------
# Findings written from the saved metrics (never hard-coded numbers)
# ---------------------------------------------------------------------------

NICE = {"pass_frequency": "pass frequency", "cosine_similarity": "profile cosine", "explainable_balanced":
        "explainable score (balanced)", "explainable_chance_creation": "explainable score (chance creation)",
        "explainable_defensive_solidity": "explainable score (defensive solidity)"}


def _nice(name):
    for suffix in ("_attack", "_defence"):
        if name.endswith(suffix):
            name = name[: -len(suffix)]
    return NICE.get(name, name.replace("_", " "))


def _join(names):
    names = [_nice(n) for n in names]
    return ", ".join(names[:-1]) + " and " + names[-1] if len(names) > 1 else (names[0] if names else "none")


def _within_findings(strat):
    out = []
    for target, label in [("attack", "Attack"), ("defence", "Defence")]:
        methods = strat["targets"][target]["methods"]
        groups = {"better": [], "tied": [], "worse": []}
        for name, r in methods.items():
            if name.startswith("individual_volume"):
                continue
            groups[ui.verdict(r["within_graph_diff_vs_individual_volume_ci95"])].append(name)
        out.append(f"<b>{label}:</b> within teams, {_join(groups['better']) if groups['better'] else 'no method'} "
                   f"{'beat' if len(groups['better']) != 1 else 'beats'} individual volume (Δ interval excludes 0)"
                   + (f"; {_join(groups['worse'])} {'are' if len(groups['worse']) > 1 else 'is'} reliably worse"
                      if groups["worse"] else "") + ".")
        rg, mlp = methods.get(f"rgcn_{target}"), methods.get(f"mlp_no_message_passing_{target}")
        if rg and mlp:
            out.append(f"<b>Message passing ({target}):</b> R-GCN {rg['within_graph_auc']:.3f} vs the same network "
                       f"without message passing {mlp['within_graph_auc']:.3f} — "
                       + ("no measurable gain from the graph." if rg["within_graph_auc"] <= mlp["within_graph_auc"] + 0.01
                          else "a small gain; check the overlapping intervals before calling it real."))
    return out


def _pooled_findings(bs):
    out = []
    for target, label in [("attack", "Attacking"), ("defence", "Defensive")]:
        better = [n for n, r in bs[target].items() if n != "pass_frequency"
                  and ui.verdict(r["diff_vs_pass_frequency_ci95"]) == "better"]
        top = max(bs[target], key=lambda n: bs[target][n]["auc"])
        out.append(f"<b>{label} co-involvement (pooled):</b> highest AUC {_nice(top)} "
                   f"({bs[target][top]['auc']:.3f}); reliably better than pass frequency: {_join(better)}.")
    out.append("Pooled AUCs can be inflated by team identity and by individual involvement — the within-team "
               "table below is the stricter test.")
    return out


def _score_vs_volume_sentence():
    strat = da.compat("stratified_metrics.json")
    if not strat:
        return ""
    parts = []
    for target, score in [("attack", "explainable_chance_creation"), ("defence", "explainable_defensive_solidity")]:
        r = strat["targets"][target]["methods"].get(score) or strat["targets"][target]["methods"].get("explainable_balanced")
        if r:
            v = ui.verdict(r["within_graph_diff_vs_individual_volume_ci95"])
            parts.append(f"{target}: {'better than' if v == 'better' else 'worse than' if v == 'worse' else 'tied with'}")
    return ("Within teams on later matches, compared with individual player volume it is " + "; ".join(parts)
            + " (see Evaluation).") if parts else ""


def _gcn_findings():
    m = da.gnn("t3", "metrics.json")
    if not m:
        return []
    r, out = m["results"], []
    sel = m.get("variant_selection_val_auc") or {}
    if "gcn_plain" in sel:
        out.append(f"Plain GCN reached validation AUC {sel['gcn_plain']:.3f}; the selected variant "
                   f"<code>{m['variant']}</code> (residual skip + degree features) reached "
                   f"{sel.get(m['variant'], float('nan')):.3f} — plain GCN over-smooths these dense graphs.")
    g, mlp, lr = (r.get(k, {}).get("roc_auc", {}).get("mean") for k in ("gcn", "mlp_no_message_passing",
                                                                       "logreg_pair_topology"))
    if g and mlp and lr:
        out.append(f"Test AUC: GCN {g:.3f} · same network without message passing {mlp:.3f} · logistic regression "
                   f"on topology features {lr:.3f}. Message passing adds little; reported as found.")
    return out


SYNERGY_LABEL = {"individual_volume": "Individual volume (baseline)", "pair_history": "Pair history",
                 "synergy_volume": "Volume × synergy", "synergy_lift": "Synergy lift alone"}


def _synergy_label(name, target):
    base, _, k = name.partition(f"_{target}")
    label = SYNERGY_LABEL.get(base, base)
    return f"{label} (k = {k.lstrip('_k')})" if k else label


def _strength(rho):
    a = abs(rho)
    return "almost none" if a < 0.1 else "weak" if a < 0.3 else "moderate" if a < 0.5 else "strong"


def synergy_tab(ctx, team):
    met, syn = da.compat("synergy_metrics.json"), da.compat("season_synergy.csv")
    if met is None or syn is None:
        st.info("Run `python -m src.models.compatibility.synergy` to build the synergy tables.")
        return
    ui.plain(ctx, "If two busy players are often involved in the same chances, that alone is not chemistry — busy "
                  "players are involved in everything. Synergy asks whether the pair does even more together than "
                  "their individual numbers suggest.")
    items = []
    for target in ("attack", "defence"):
        p = met["targets"][target]["persistence"]
        items.append((f"Is {target} synergy a stable trait?", f"{_strength(p['spearman']).capitalize()} "
                      f"persistence (ρ = {p['spearman']:.2f})",
                      f"95 % CI {ui.fmt_ci(p['spearman_ci95'])} · {p['n_pairs']} pairs with ≥ 270 shared minutes: "
                      "past synergy vs synergy in the next match"))
    adds, details = [], []
    for target in ("attack", "defence"):
        blend = met["targets"][target]["methods"].get(f"synergy_volume_{target}")
        if blend:
            v = ui.verdict(blend["diff_vs_individual_volume_ci95"])
            adds += [target] if v == "better" else []
            details.append(f"{target}: {blend['within_graph_auc']:.3f} {ui.verdict_html(v)}")
    if details:
        items.append(("Does synergy add to volume?", f"Yes, for {' and '.join(adds)}" if adds else
                      "No reliable gain over volume", "Volume × synergy vs individual volume, within teams · "
                      + " · ".join(details)))
    ui.takeaways(items, title="Key findings · pair synergy")

    rows = []
    for target in ("attack", "defence"):
        for name, r in met["targets"][target]["methods"].items():
            rows.append({"Target": target, "Method": _synergy_label(name, target),
                         "Within-team AUC": r["within_graph_auc"],
                         "95% CI": ui.fmt_ci(r["within_graph_auc_ci95"]),
                         "Δ vs volume (95% CI)": ui.fmt_ci(r["diff_vs_individual_volume_ci95"]),
                         "Verdict": ui.verdict(r["diff_vs_individual_volume_ci95"])})
    with ui.panel("Evaluation on later matches (rolling forecast, within each team)",
                  "Expected joint rate E = c_team · r_u · r_v (independence); observed joint rate J per 90 shared "
                  "minutes; credibility rate R = (J·m + E·k)/(m + k); synergy S = R / E. k = prior strength in shared "
                  "minutes (default 270; 90 and 810 are sensitivity checks). " + ui.tag_html("stat") + ui.tag_html("desc"),
                  key="syn_eval"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "Target": st.column_config.TextColumn(width=70),
            "Method": st.column_config.TextColumn(width=210),
            "Within-team AUC": st.column_config.NumberColumn(format="%.3f", width=110),
            "Verdict": st.column_config.TextColumn(width=70)})
        lines = []
        for target in ("attack", "defence"):
            t = met["targets"][target]["methods"]
            lift, blend = t.get(f"synergy_lift_{target}"), t.get(f"synergy_volume_{target}")
            if lift and blend:
                lines.append(f"<b>{target.title()}:</b> synergy lift alone {lift['within_graph_auc']:.3f} "
                             f"{ui.verdict_html(ui.verdict(lift['diff_vs_individual_volume_ci95']))}; "
                             f"volume × synergy {blend['within_graph_auc']:.3f} "
                             f"{ui.verdict_html(ui.verdict(blend['diff_vs_individual_volume_ci95']))} vs individual volume.")
        ui.evidence(lines)

    with ui.toolbar("syn"):
        c1, c2 = st.columns([1, 1.4])
        target = c1.radio("Target", ["attack", "defence"], horizontal=True, key="syn_target")
        min_rel = c2.slider("Minimum reliability", 0.0, 0.95, 0.5, 0.05, key="syn_rel",
                            help="m / (m + 270): 0.5 = 270 shared minutes, 0.9 = 2,430")
    t = syn[(syn["team"] == team) & (syn["reliability"] >= min_rel)].sort_values(f"synergy_{target}", ascending=False)
    if len(t):
        r0 = t.iloc[0]
        title = (f"Highest {target} synergy in {ui.esc(da.short(team))}: {ui.esc(r0['player_u'])} + "
                 f"{ui.esc(r0['player_v'])} (S = {r0[f'synergy_{target}']:.2f})")
    else:
        title = f"No {ui.esc(da.short(team))} pairs reach reliability {min_rel:.2f}"
    with ui.panel(title, f"{len(t)} pairs · S = 1 means exactly as often as their individual involvement predicts.",
                  key="syn_table"):
        st.dataframe(t[["player_u", "player_v", "shared_minutes", "reliability", f"observed_p90_{target}",
                        f"expected_p90_{target}", f"synergy_{target}"]].rename(columns={
            "player_u": "Player", "player_v": "Partner", "shared_minutes": "Shared min", "reliability": "Reliability",
            f"observed_p90_{target}": "Observed /90", f"expected_p90_{target}": "Expected /90",
            f"synergy_{target}": "Synergy (1 = as expected)"}), hide_index=True, height=360,
            column_config={"Shared min": st.column_config.NumberColumn(format="%.0f"),
                           "Reliability": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                           "Observed /90": st.column_config.NumberColumn(format="%.2f"),
                           "Expected /90": st.column_config.NumberColumn(format="%.2f"),
                           "Synergy (1 = as expected)": st.column_config.NumberColumn(format="%.2f")})
    ui.limitation("Synergy is a descriptive summary of one season. Its low persistence means a high value is "
                  "mostly noise plus context (opponents, game state), not a repeatable partnership effect.")
