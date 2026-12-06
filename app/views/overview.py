import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.config import PRIMARY_TEAM
from src.viz.pitch import ACCENT, GOLD, RED, style_figure


def render(ctx):
    st.markdown(
        '<div class="ss-hero"><h1>SquadSync — Football Deep Learning Intelligence</h1>'
        f'<p>Graph neural networks, neural xG and transparent decision support on real StatsBomb event data · '
        f'<b>{PRIMARY_TEAM}, 1. Bundesliga 2023/24</b></p></div>', unsafe_allow_html=True)

    ts = da.csv("team_match_stats.csv")
    lev = ts[ts["team"] == PRIMARY_TEAM].sort_values("match_date")
    manifest = da.artifact_json(str(da.PROCESSED_DIR / "data_manifest.json"))
    w = int((lev["points"] == 3).sum())
    d = int((lev["points"] == 1).sum())
    lo = int((lev["points"] == 0).sum())

    c = st.columns(6)
    c[0].metric("Matches analysed", len(lev))
    c[1].metric("Record (W-D-L)", f"{w}-{d}-{lo}")
    c[2].metric("Goals for / against", f"{int(lev['goals_for'].sum())} / {int(lev['goals_against'].sum())}")
    c[3].metric("xG for / against", f"{lev['xg'].sum():.1f} / {lev['xg_against'].sum():.1f}",
                help="StatsBomb xG (reference model) summed over the season.")
    c[4].metric("Passes analysed", f"{manifest['rows']['passes.csv']:,}")
    c[5].metric("Shots for xG model", f"{manifest['rows'].get('xg_pool_shots.csv', 0) + manifest['rows']['shots.csv']:,}")

    ui.plain(ctx, "SquadSync turns raw match events (every pass, shot and tackle) into explainable insights: "
                  "who complements whom, how a team's passing structure depends on key players, how likely a shot "
                  "was to be scored, and which formation suits the squad.")

    st.markdown("### Modules")
    gm = da.gnn("t3", "metrics.json")
    cm = da.compat("bootstrap_ci.json")
    xm = da.xg("metrics.json")
    cols = st.columns(4)
    with cols[0]:
        body = "Separates similarity from compatibility. Explainable pair score + relational GNN over directed, " \
               "multi-type interaction graphs; passing-link GCN kept as baseline."
        if cm:
            body += (f"<br><br><b>Held-out defensive co-involvement AUC:</b> explainable score "
                     f"{cm['defence']['explainable_balanced']['auc']:.3f} vs pass frequency "
                     f"{cm['defence']['pass_frequency']['auc']:.3f}")
        ui.card("Player Compatibility", body, ("gnn", "rule"))
    with cols[1]:
        ui.card("Team Chemistry", "Weighted passing graphs, centrality, strong / weak / underused links and "
                "structural player-removal simulations (graph theory, not prediction).", ("graph",))
    with cols[2]:
        body = "PyTorch MLP on pre-shot features incl. freeze frames, vs logistic regression and StatsBomb's xG."
        if xm:
            r = xm["results"]["ext"]
            body += (f"<br><br><b>Leverkusen 23/24 (unseen) AUC:</b> MLP {r['mlp']['roc_auc']:.3f} · "
                     f"LogReg {r['logreg_all_features']['roc_auc']:.3f} · StatsBomb {r['statsbomb_xg_reference']['roc_auc']:.3f}")
        ui.card("Neural xG", body, ("nn",))
    with cols[3]:
        ui.card("Formation Intelligence", "Ranks 4-3-3, 4-2-3-1, 4-4-2, 3-5-2, 3-4-3 with player-role fit "
                "(Hungarian assignment), objective, opponent tendencies and observed usage. Not a trained model.",
                ("rule",))

    st.markdown("### Season timeline")
    fig = go.Figure()
    fig.add_bar(x=lev["match_date"], y=lev["xg"], name="xG for", marker_color=ACCENT,
                customdata=lev[["opponent", "goals_for", "goals_against", "venue"]].to_numpy(),
                hovertemplate="%{x}<br>vs %{customdata[0]} (%{customdata[3]})<br>%{customdata[1]}–%{customdata[2]}"
                              "<br>xG for %{y:.2f}<extra></extra>")
    fig.add_bar(x=lev["match_date"], y=-lev["xg_against"], name="xG against", marker_color=RED,
                hovertemplate="%{x}<br>xG against %{customdata:.2f}<extra></extra>", customdata=lev["xg_against"])
    fig.add_scatter(x=lev["match_date"], y=lev["goals_for"] - lev["goals_against"], mode="markers", name="Goal difference",
                    marker=dict(color=GOLD, size=9, symbol="diamond"))
    fig.update_layout(barmode="relative", yaxis_title="xG (against shown negative)", hovermode="closest")
    st.plotly_chart(style_figure(fig, 340))

    with st.expander("Match-by-match table", expanded=ctx["coach"]):
        view = lev[["match_date", "opponent", "venue", "goals_for", "goals_against", "xg", "xg_against",
                    "pass_share", "ppda", "high_press_share"]].rename(columns={
            "match_date": "Date", "opponent": "Opponent", "venue": "Venue", "goals_for": "GF", "goals_against": "GA",
            "xg": "xG", "xg_against": "xGA", "pass_share": "Pass share %", "ppda": "PPDA", "high_press_share": "High press %"})
        st.dataframe(view, hide_index=True)

    st.markdown("### Scope, evidence and limitations")
    a, b = st.columns(2)
    with a:
        ui.evidence([
            "<b>Source:</b> StatsBomb Open Data (event data + shot freeze frames). Raw JSON cached under data/raw/.",
            "<b>Team in focus:</b> Bayer Leverkusen 2023/24 — the season fully available in open data. "
            "Current-season data for other clubs (e.g. Arsenal) is not openly available, so it is not shown.",
            "<b>Splits:</b> every model is evaluated on matches it never saw (chronological for graph models, "
            "grouped by match for xG, plus a different season as external test).",
        ])
    with b:
        ui.limitation("34 matches of one dominant team is a small, biased sample; opponents appear only in matches "
                      "against Leverkusen. Treat all model outputs as experimental decision support, not truth.")
        ui.limitation("Event data contains on-ball actions only. Off-ball runs are never measured; where needed "
                      "they are approximated by clearly labelled event-derived proxies.")
