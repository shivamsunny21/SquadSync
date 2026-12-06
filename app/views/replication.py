"""Replication study: the same pipeline and protocol on Leverkusen 2023/24 and the Premier League 2015/16."""

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.viz.pitch import BLUE, GRID, ORANGE, SURFACE, style_figure

DS = {"leverkusen_2023_24": ("Leverkusen 23/24", BLUE, "circle"), "epl_2015_16": ("Premier League 15/16", ORANGE, "diamond")}
METHOD_LABEL = {
    "individual_volume": "Individual volume (baseline)", "pair_history": "Pair history",
    "pass_frequency": "Pass frequency", "cosine_similarity": "Profile cosine",
    "explainable_balanced": "Explainable score · balanced", "explainable_chance_creation": "Explainable · chance creation",
    "explainable_defensive_solidity": "Explainable · defensive solidity", "logreg_tabular": "Logistic regression",
    "mlp_no_message_passing": "MLP (no message passing)", "rgcn": "R-GCN",
}
XG_LABEL = {"logreg_distance_angle": "LogReg · distance + angle", "logreg_all_features": "LogReg · all features",
            "gradient_boosting": "Gradient boosting", "gradient_boosting_isotonic": "Gradient boosting · isotonic",
            "mlp": "Neural MLP", "statsbomb_xg_reference": "StatsBomb xG (reference)"}


def _base(name):
    for suffix in ("_attack", "_defence"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _load():
    out = {}
    for d in DS:
        out[d] = {k: da.other_dataset(d, rel) for k, rel in [
            ("strat", "compatibility/stratified_metrics.json"), ("compat", "compatibility/metrics.json"),
            ("gnn", "gnn/t3/metrics.json"), ("xg", "xg/metrics.json"), ("syn", "compatibility/synergy_metrics.json")]}
    return out


def _forest(rows, title, xaxis, height):
    """rows: list of (label, dataset, value, lo, hi). One axis, two series offset vertically."""
    labels = list(dict.fromkeys(r[0] for r in rows))
    ypos = {lab: i for i, lab in enumerate(labels)}
    fig = go.Figure()
    for j, (d, (name, color, sym)) in enumerate(DS.items()):
        rr = [r for r in rows if r[1] == d]
        if not rr:
            continue
        off = -0.17 if j == 0 else 0.17
        fig.add_trace(go.Scatter(
            x=[r[2] for r in rr], y=[ypos[r[0]] + off for r in rr], mode="markers", name=name,
            marker=dict(size=10, color=color, symbol=sym, line=dict(color=SURFACE, width=2)),
            error_x=dict(type="data", symmetric=False, array=[r[4] - r[2] for r in rr],
                         arrayminus=[r[2] - r[3] for r in rr], color=color, thickness=1.5, width=0),
            customdata=[[r[0], r[3], r[4]] for r in rr],
            hovertemplate=f"<b>{name}</b><br>%{{customdata[0]}}<br>%{{x:.3f}} [%{{customdata[1]:.3f}}, "
                          f"%{{customdata[2]:.3f}}]<extra></extra>"))
    fig.update_layout(title=title or None, xaxis_title=xaxis,
                      yaxis=dict(tickmode="array", tickvals=list(ypos.values()), ticktext=labels, autorange="reversed",
                                 showgrid=False))
    fig.add_vline(x=0.5, line_color=GRID)
    return style_figure(fig, height)


def _best(rows, dataset, exclude=()):
    rr = [r for r in rows if r[1] == dataset and r[0] not in exclude]
    return max(rr, key=lambda r: r[2]) if rr else None


def render(ctx):
    data = _load()
    ui.page_header("Replication study", "Everything was first built on Bayer Leverkusen 2023/24 — 34 matches of one "
                   "dominant team. The same code and protocol were then re-run, unchanged, on all 380 Premier League "
                   "2015/16 matches. Which findings survive a full league?",
                   ["Research · both datasets", "Leverkusen 23/24 → Premier League 15/16"], ("sb",))
    ready = [d for d in DS if data[d]["strat"]]
    if len(ready) < 2:
        st.warning("Both datasets need their artifacts (compatibility, GNN, xG) for this page.")
        return
    L, E = data["leverkusen_2023_24"], data["epl_2015_16"]
    rows = claims(L, E)
    same = [r for r in rows if r["Replicates?"].startswith("✓")]
    diff = [r for r in rows if not r["Replicates?"].startswith("✓")]
    ui.takeaways([
        ("Claims that replicate", f"{len(same)} of {len(rows)}",
         "Same verdict on both datasets, from 95 % bootstrap intervals of the difference"),
        ("Claims that changed", f"{len(diff)}" if diff else "None",
         ("; ".join(ui.esc(r["Claim"]) for r in diff[:2]) + (" …" if len(diff) > 2 else "")) if diff
         else "Every claim gives the same verdict on both datasets"),
        ("Why the league matters", f"{L['compat']['split']['test']['graphs']} → {E['compat']['split']['test']['graphs']}"
         " test graphs", "Ten times more test data: intervals shrink and small effects become decidable"),
    ], title="Key findings · replication")
    ui.kpis([
        dict(label="Compatibility test graphs",
             value=f"{L['compat']['split']['test']['graphs']} → {E['compat']['split']['test']['graphs']}",
             help="Team-match graphs in the chronological test split (Leverkusen → Premier League)"),
        dict(label="Test pairs", value=f"{L['compat']['split']['test']['pairs']:,} → "
                                       f"{E['compat']['split']['test']['pairs']:,}"),
        dict(label="xG unseen-season shots",
             value=f"{L['xg']['data']['external_shots']:,} → {E['xg']['data']['external_shots']:,}"),
        dict(label="Team-identity shortcut",
             value=f"{L['strat']['targets']['attack']['team_indicator_auc']:.2f} → "
                   f"{E['strat']['targets']['attack']['team_indicator_auc']:.2f}",
             help="Attack target: pooled AUC of a flag that only says 'focus-team pair'. 0.5 = no shortcut."),
    ])

    with ui.panel(f"{len(same)} of {len(rows)} claims give the same verdict on both datasets",
                  "'Better / tied / worse' come from 95 % bootstrap intervals of the difference (whole graphs or "
                  "matches resampled). 'Replicates' = same verdict on both datasets.", key="rp_claims"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
            "Claim": st.column_config.TextColumn(width=450),
            "Leverkusen 23/24": st.column_config.TextColumn(width=200),
            "Premier League 15/16": st.column_config.TextColumn(width=200),
            "Replicates?": st.column_config.TextColumn(width=100)})

    ui.section("Within-team compatibility on later matches",
               "Same split rule (22:6:6 of the season, by date), same labels (above the training median), same "
               "evaluation. Intervals shrink on the Premier League because there are ten times more test graphs.")
    a, b = st.columns(2)
    for col, target in [(a, "attack"), (b, "defence")]:
        rows_f = []
        for d in DS:
            for name, r in data[d]["strat"]["targets"][target]["methods"].items():
                base = _base(name)
                if base in ("cosine_similarity",):
                    continue
                lo, hi = r["within_graph_auc_ci95"]
                rows_f.append((METHOD_LABEL.get(base, base), d, r["within_graph_auc"], lo, hi))
        top = _best(rows_f, "epl_2015_16")
        with col:
            with ui.panel(f"{target.title()}: best on the Premier League is {ui.esc(top[0])}, AUC {top[2]:.3f}" if top
                          else f"{target.title()} co-involvement",
                          "Mean within-team AUC with 95 % CI; 0.5 = chance. ● Leverkusen, ◆ Premier League.",
                          key=f"rp_{target}"):
                st.plotly_chart(_forest(rows_f, None, "mean within-team AUC (95% CI)", 470))

    rows_x = []
    for d in DS:
        x = data[d]["xg"]
        for k_, ci in x["results"]["ext_bootstrap_ci95"].items():
            rows_x.append((XG_LABEL.get(k_, k_), d, x["results"]["ext"][k_]["roc_auc"], *ci["roc_auc"]))
    ref = (XG_LABEL["statsbomb_xg_reference"],)
    bl, be = _best(rows_x, "leverkusen_2023_24", ref), _best(rows_x, "epl_2015_16", ref)
    if bl and be and bl[0] == be[0]:
        xg_title = (f"xG: {ui.esc(be[0])} is our best model on both unseen seasons (AUC {be[2]:.3f} Premier League, "
                    f"{bl[2]:.3f} Leverkusen)")
    elif bl and be:
        xg_title = (f"xG: best of our models is {ui.esc(be[0])} on the Premier League (AUC {be[2]:.3f}) and "
                    f"{ui.esc(bl[0])} on Leverkusen (AUC {bl[2]:.3f})")
    else:
        xg_title = "xG on each unseen season"
    with ui.panel(xg_title,
                  f"ROC-AUC with 95 % CI. xG training pools exclude the evaluated competition: "
                  f"{ui.esc(L['xg']['data']['external'])} vs {ui.esc(E['xg']['data']['external'])}. Both are scored "
                  "against StatsBomb's own xG as a reference.", key="rp_xg"):
        fig = _forest(rows_x, None, "ROC-AUC (95% CI)", 420)
        fig.layout.shapes = ()
        st.plotly_chart(fig)

    ui.limitation("Two seasons, two leagues, eight years apart. Agreement makes a finding more credible; "
                  "disagreement may reflect the league, the era or the single-team sample — it cannot say which.")
    st.caption("Source files: artifacts/ (Leverkusen) and artifacts/datasets/epl_2015_16/ (Premier League).")


def _v(ci, higher=True):
    return {"better": "✓ better", "worse": "✗ worse", "tied": "≈ tied"}[ui.verdict(ci, higher)]


def claims(L, E):
    rows = []

    def add(claim, lv, ev, same=None):
        rows.append({"Claim": claim, "Leverkusen 23/24": lv, "Premier League 15/16": ev,
                     "Replicates?": ("✓ yes" if (lv == ev if same is None else same) else "✗ differs")})

    def wv(D, target, method):
        r = D["strat"]["targets"][target]["methods"].get(method)
        return _v(r["within_graph_diff_vs_individual_volume_ci95"]) if r else "–"

    add("Explainable defensive score vs individual volume (within team)",
        wv(L, "defence", "explainable_defensive_solidity"), wv(E, "defence", "explainable_defensive_solidity"))
    add("Explainable chance-creation score vs individual volume (within team)",
        wv(L, "attack", "explainable_chance_creation"), wv(E, "attack", "explainable_chance_creation"))
    add("R-GCN vs individual volume · defence", wv(L, "defence", "rgcn_defence"), wv(E, "defence", "rgcn_defence"))
    add("R-GCN vs individual volume · attack", wv(L, "attack", "rgcn_attack"), wv(E, "attack", "rgcn_attack"))

    def mp(D, target):
        m = D["strat"]["targets"][target]["methods"]
        g, n = m[f"rgcn_{target}"]["within_graph_auc"], m[f"mlp_no_message_passing_{target}"]["within_graph_auc"]
        ok = g <= n + 0.01
        return f"{g:.3f} vs {n:.3f} ({'no gain' if ok else 'gain'})", ok
    for target in ("attack", "defence"):
        (lt, lok), (et, eok) = mp(L, target), mp(E, target)
        add(f"R-GCN vs same network without message passing · {target}", lt, et,
            same=lok == eok)

    lg, eg = L["gnn"]["results"], E["gnn"]["results"]
    add("Passing-link GCN ≈ same network without message passing (test AUC)",
        f"{lg['gcn']['roc_auc']['mean']:.3f} vs {lg['mlp_no_message_passing']['roc_auc']['mean']:.3f}",
        f"{eg['gcn']['roc_auc']['mean']:.3f} vs {eg['mlp_no_message_passing']['roc_auc']['mean']:.3f}",
        same=all(abs(g["gcn"]["roc_auc"]["mean"] - g["mlp_no_message_passing"]["roc_auc"]["mean"]) < 0.02 for g in (lg, eg)))

    lt, et = (D["strat"]["targets"]["attack"]["team_indicator_auc"] for D in (L, E))
    add("Pooled attack AUC inflated by team identity (indicator AUC > 0.55)", f"{lt:.3f}", f"{et:.3f}",
        same=(lt > 0.55) == (et > 0.55))

    def xv(D, k):
        d = D["xg"]["results"].get("ext_paired_diff_vs_logreg_ci95", {}).get(k)
        return _v(d["roc_auc"]) if d else "–"
    add("xG: neural MLP vs logistic regression (unseen season, paired)", xv(L, "mlp"), xv(E, "mlp"))
    add("xG: gradient boosting vs logistic regression (unseen season, paired)", xv(L, "gradient_boosting"),
        xv(E, "gradient_boosting"))

    if L["syn"] and E["syn"]:
        def per(D):
            p = D["syn"]["targets"]["attack"]["persistence"]
            return f"ρ = {p['spearman']:.2f} [{p['spearman_ci95'][0]:.2f}, {p['spearman_ci95'][1]:.2f}]", p["spearman"] < 0.2
        (lt, lok), (et, eok) = per(L), per(E)
        add("Pair synergy is NOT a stable trait (attack persistence ρ < 0.2)", lt, et, same=lok == eok)
    return rows
