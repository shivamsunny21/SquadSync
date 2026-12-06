import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.features.shot_features import shot_angle, shot_distance
from src.viz.pitch import (AQUA, BLUE, INK, INK2, MAGENTA, ORANGE, YELLOW, freeze_frame_figure, rgba, shot_map_figure,
                           style_figure, vertical_half_pitch)

MODEL_LABEL = {"logreg_distance_angle": "LogReg · distance + angle", "logreg_all_features": "LogReg · all features",
               "gradient_boosting": "Gradient boosting", "gradient_boosting_isotonic": "Gradient boosting · isotonic",
               "mlp": "Neural MLP", "statsbomb_xg_reference": "StatsBomb xG (reference)"}
MODEL_COLOR = {"mlp": BLUE, "gradient_boosting": ORANGE, "logreg_all_features": AQUA,
               "gradient_boosting_isotonic": YELLOW, "logreg_distance_angle": MAGENTA, "statsbomb_xg_reference": INK2}
SIZE_COL = {"xg_gbm": "Gradient boosting xG", "xg_mlp": "Neural xG", "xg_logreg": "LogReg xG",
            "statsbomb_xg": "StatsBomb xG"}


def render(ctx):
    m = da.xg("metrics.json")
    ext_name = m["data"]["external"]
    ui.header("Expected goals (xG)", "The probability that a shot becomes a goal, judged only from what is known "
              "when it is taken. Our models never see the season shown here during training.",
              eyebrow=f"{da.SHORT_LABEL.get(da.DATASET, da.DATASET)} · evaluated on {ext_name}")
    ui.tags("nn", "ml")
    ui.plain(ctx, "xG answers: how often is a shot like this scored? It looks at where the shot is from, how it is "
                  "struck, the assist, and where defenders and the goalkeeper stand.")
    shots = da.xg("primary_shot_predictions.csv")
    sub = st.tabs(["Shot map & inspection", "Model performance", "Interactive model probe"])
    with sub[0]:
        shot_explorer(ctx, shots)
    with sub[1]:
        performance(ctx, m, shots)
    with sub[2]:
        probe(ctx)


def _findings(m):
    ext = m["results"]["ext"]
    diffs = m["results"].get("ext_paired_diff_vs_logreg_ci95", {})
    ours = [k for k in ext if k not in ("statsbomb_xg_reference",)]
    best = max(ours, key=lambda k: ext[k]["roc_auc"])
    lines = [f"Highest AUC among our models on the unseen season: <b>{MODEL_LABEL[best]}</b> "
             f"({ext[best]['roc_auc']:.3f}); StatsBomb's commercial model (richer inputs) "
             f"{ext['statsbomb_xg_reference']['roc_auc']:.3f} is the reference ceiling."]
    for k in ("mlp", "gradient_boosting", "statsbomb_xg_reference"):
        if k in diffs:
            lines.append(f"{MODEL_LABEL[k]} vs LogReg · all features (paired match bootstrap, AUC difference "
                         f"{ui.fmt_ci(diffs[k]['roc_auc'])}): {ui.verdict_html(ui.verdict(diffs[k]['roc_auc']))}")
    if "logreg_distance_angle" in diffs:
        lines.append("Freeze-frame, assist and technique features add real signal: distance + angle alone is "
                     f"{ui.verdict_html(ui.verdict(diffs['logreg_distance_angle']['roc_auc']))} vs all features.")
    return lines


def performance(ctx, m, shots):
    d = m["data"]
    st.caption(f"Training {d['train_shots']:,} shots from {d['train_matches']:,} matches · validation {d['val_shots']:,} · "
               f"test {d['test_shots']:,} (split by match) · unseen season {d['external_shots']:,} shots: {d['external']}. "
               f"Penalties excluded from the models (assigned the training conversion rate "
               f"{d['penalty_conversion_rate']:.3f}).")
    diffs = m["results"].get("ext_paired_diff_vs_logreg_ci95", {})
    rows = []
    for split, name in [("ext", "Unseen season"), ("test", "Held-out matches (pool)")]:
        for k, r in m["results"][split].items():
            row = {"Evaluation set": name, "Model": MODEL_LABEL[k], "ROC-AUC": r["roc_auc"], "Log loss": r["log_loss"],
                   "Brier": r["brier"], "ECE": r["ece"], "Mean xG": r["mean_pred"], "Goal rate": r["goal_rate"]}
            row["AUC 95% CI"] = row["Δ AUC vs LogReg-all (paired)"] = ""
            if split == "ext":
                row["AUC 95% CI"] = ui.fmt_ci(m["results"]["ext_bootstrap_ci95"][k]["roc_auc"])
                if k in diffs:
                    row["Δ AUC vs LogReg-all (paired)"] = ui.fmt_ci(diffs[k]["roc_auc"])
            rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, column_config={
        **{c: st.column_config.NumberColumn(format="%.4f") for c in
           ["ROC-AUC", "Log loss", "Brier", "ECE", "Mean xG", "Goal rate"]},
        "Δ AUC vs LogReg-all (paired)": st.column_config.TextColumn("Δ AUC vs LogReg-all")})
    st.caption("Intervals are reported for the unseen season only (match-level bootstrap); the held-out pool "
               "rows are a sanity check on the training competitions.")
    s = m["results"]["mlp_seed_summary"]
    st.caption(f"MLP across 5 seeds: test AUC {s['test_roc_auc']['mean']:.4f} ± {s['test_roc_auc']['std']:.4f}, "
               f"unseen-season AUC {s['ext_roc_auc']['mean']:.4f} ± {s['ext_roc_auc']['std']:.4f}; deployed seed "
               f"chosen by validation log loss. Gradient boosting: tree count chosen on validation log loss; the "
               f"isotonic version is calibrated on validation. StatsBomb xG is a reference only — never an input.")
    ui.evidence(_findings(m))

    a, b = st.columns(2)
    with a:
        default = [k for k in ("mlp", "gradient_boosting", "logreg_all_features", "statsbomb_xg_reference")
                   if k in m["calibration"]["ext"]]
        pick = st.multiselect("Models in the calibration chart", list(m["calibration"]["ext"]), default=default,
                              format_func=MODEL_LABEL.get, key="xg_cal_models")
        fig = go.Figure()
        fig.add_scatter(x=[0, 0.8], y=[0, 0.8], mode="lines", line=dict(color=INK2, width=1), name="perfect",
                        hoverinfo="skip")
        for k in pick:
            c = m["calibration"]["ext"][k]
            fig.add_scatter(x=c["mean_predicted"], y=c["fraction_goals"], mode="lines+markers", name=MODEL_LABEL[k],
                            line=dict(color=MODEL_COLOR[k], width=2), marker=dict(size=8),
                            hovertemplate=MODEL_LABEL[k] + "<br>predicted %{x:.3f}<br>observed %{y:.3f}<extra></extra>")
        fig.update_layout(title="Calibration on the unseen season (decile bins)", xaxis_title="predicted xG",
                          yaxis_title="observed goal rate")
        # Five entries would wrap above the plot; the top-left corner is empty (points lie near the diagonal).
        fig = style_figure(fig, 400, legend_top=False)
        fig.update_layout(legend=dict(x=0.02, y=0.98, xanchor="left", yanchor="top", bgcolor="rgba(22,27,34,0.85)"))
        st.plotly_chart(fig)
    with b:
        hist = da.xg("training_history.csv")
        fig = go.Figure()
        for seed, h in hist.groupby("seed"):
            fig.add_scatter(x=h["epoch"], y=h["train_loss"], mode="lines", line=dict(color=BLUE, width=1.5),
                            name="train", legendgroup="t", showlegend=bool(seed == 42))
            fig.add_scatter(x=h["epoch"], y=h["val_loss"], mode="lines", line=dict(color=ORANGE, width=1.5),
                            name="validation", legendgroup="v", showlegend=bool(seed == 42))
        fig.update_layout(title="MLP training / validation loss (5 seeds, early stopping)", xaxis_title="epoch",
                          yaxis_title="binary cross-entropy")
        st.plotly_chart(style_figure(fig, 400))
    a, b = st.columns(2)
    with a:
        col = "xg_gbm" if "xg_gbm" in shots else "xg_mlp"
        ns = shots[shots["shot_type"] != "Penalty"]
        fig = go.Figure()
        fig.add_histogram(x=ns.loc[ns["goal"] == 0, col], name="no goal", marker_color=BLUE, opacity=0.75,
                          histnorm="probability density", nbinsx=40, marker_line_width=0)
        fig.add_histogram(x=ns.loc[ns["goal"] == 1, col], name="goal", marker_color=ORANGE, opacity=0.75,
                          histnorm="probability density", nbinsx=40, marker_line_width=0)
        fig.update_layout(barmode="overlay", title=f"{SIZE_COL[col]} by outcome (unseen season)",
                          xaxis_title="predicted xG", yaxis_title="density")
        st.plotly_chart(style_figure(fig, 360))
    with b:
        imp = da.xg("permutation_importance.csv").head(12)
        fig = go.Figure(go.Bar(x=imp["log_loss_increase"], y=imp["feature"], orientation="h", marker_color=BLUE,
                               marker_line_width=0, width=0.6,
                               hovertemplate="%{y}: +%{x:.4f} log loss<extra></extra>"))
        fig.update_layout(title="MLP permutation importance (log-loss increase, test set)",
                          yaxis=dict(autorange="reversed"), xaxis_title="log-loss increase when shuffled")
        st.plotly_chart(style_figure(fig, 360))
    n_goals = int(shots.loc[shots["shot_type"] != "Penalty", "goal"].sum())
    ui.limitation(f"Unseen-season evaluation uses {d['external_shots']:,} non-penalty shots ({n_goals} goals) — read "
                  "the bootstrap intervals, not just the point estimates. Freeze frames show visible players only; "
                  "off-camera defenders are missing.")


def shot_explorer(ctx, shots):
    c1, c2, c3, c4 = st.columns([1.1, 2.2, 1.1, 1])
    team = c1.selectbox("Team", da.teams(), key="xg_team_pick")
    m = da.match_options(team)
    label = c2.selectbox("Match", ["Whole season"] + m["label"].tolist(), key=f"xg_match_{team}")
    side = c3.radio("Shots by", [team, "Opponents"], horizontal=True, key=f"xg_side_{team}")
    size_opts = [c for c in SIZE_COL if c in shots]
    xg_col = c4.selectbox("Size by", size_opts, format_func=SIZE_COL.get, key="xg_size")

    s = shots[shots["match_id"].isin(m["match_id"])]
    if label != "Whole season":
        s = s[s["match_id"] == int(m.loc[m["label"] == label, "match_id"].iloc[0])]
    s = (s[s["team"] == team] if side == team else s[s["team"] != team]).reset_index(drop=True)

    k = st.columns(4)
    k[0].metric("Shots", len(s))
    k[1].metric("Goals", int(s["goal"].sum()))
    k[2].metric(SIZE_COL[xg_col], f"{s[xg_col].sum():.2f}")
    k[3].metric("StatsBomb xG", f"{s['statsbomb_xg'].sum():.2f}")

    left, right = st.columns([1.35, 1])
    sel = None
    with left:
        if label != "Whole season":
            options = [f"{r.minute}' {r.player} · {r.post_outcome} · xG {getattr(r, xg_col):.2f}" for r in s.itertuples()]
            pick = st.selectbox("Inspect shot", ["—"] + options, key=f"xg_pick_{label}_{side}")
            sel = s.iloc[options.index(pick)] if pick != "—" else None
        else:
            st.caption("Pick a single match to inspect individual shots and their freeze frames.")
        who = team if side == team else f"{team}'s opponents"
        st.plotly_chart(shot_map_figure(s, xg_col=xg_col, selected=sel,
                                        title=f"{who} · {label if label != 'Whole season' else 'whole season'}"))
    with right:
        if sel is None:
            st.markdown(f"**Top players by {SIZE_COL[xg_col]}**")
            top = (s.groupby("player").agg(shots=("goal", "size"), goals=("goal", "sum"), xg=(xg_col, "sum"),
                                           sb_xg=("statsbomb_xg", "sum")).sort_values("xg", ascending=False).head(12))
            top["goals − xG"] = top["goals"] - top["xg"]
            st.dataframe(top.reset_index().rename(columns={"player": "Player", "shots": "Shots", "goals": "Goals",
                                                           "xg": "xG", "sb_xg": "SB xG", "goals − xG": "G − xG"}),
                         hide_index=True, column_config={
                             "Player": st.column_config.TextColumn(width=170),
                             "Shots": st.column_config.NumberColumn(width=48),
                             "Goals": st.column_config.NumberColumn(width=48),
                             "xG": st.column_config.NumberColumn(format="%.2f", width=56),
                             "SB xG": st.column_config.NumberColumn(format="%.2f", width=56,
                                                                    help="StatsBomb's own xG (reference)"),
                             "G − xG": st.column_config.NumberColumn(format="%+.2f", width=60)})
        else:
            ff = da.csv("shot_freeze_frames.csv")
            frame = ff[ff["shot_id"] == sel["shot_id"]]
            st.plotly_chart(freeze_frame_figure(sel, frame))
            cols = st.columns(4)
            for col, (c, lab) in zip(cols, [("xg_gbm", "Boosting"), ("xg_mlp", "Neural"), ("xg_logreg", "LogReg"),
                                             ("statsbomb_xg", "StatsBomb")]):
                if c in sel:
                    col.metric(f"{lab} xG", f"{sel[c]:.3f}")
            facts = {
                "Outcome": sel["post_outcome"], "Distance (yd)": f"{sel['distance']:.1f}",
                "Visible goal angle (°)": f"{math.degrees(sel['angle']):.1f}",
                "Body part / technique": f"{sel['body_part']} / {sel['technique']}",
                "Shot type / play pattern": f"{sel['shot_type']} / {sel['play_pattern']}",
                "Under pressure / first time": f"{bool(sel['under_pressure'])} / {bool(sel['first_time'])}",
                "Assist": ("cross" if sel["assist_cross"] else "through ball" if sel["assist_through_ball"]
                           else "cut-back" if sel["assist_cut_back"] else "pass" if sel["assisted"] else "none"),
                "Defenders in shooting cone": f"{sel['n_def_in_cone']:.0f}" if pd.notna(sel["n_def_in_cone"]) else "n/a",
                "Nearest defender (yd)": f"{sel['nearest_def_dist']:.1f}" if pd.notna(sel["nearest_def_dist"]) else "n/a",
                "GK distance to goal (yd)": f"{sel['gk_dist_to_goal']:.1f}" if pd.notna(sel["gk_dist_to_goal"]) else "n/a",
            }
            st.dataframe(pd.DataFrame([(k, str(v)) for k, v in facts.items()], columns=["Pre-shot feature", "Value"]),
                         hide_index=True)


def probe(ctx):
    st.markdown("Move the inputs to see how the trained models respond. This queries the saved models with a "
                "hand-specified situation (an inference probe — not training data).")
    pred = da.xg_predictor(str(da.XG_DIR))
    a, b, c = st.columns(3)
    x = a.slider("Shot x (yards from own goal line)", 80.0, 119.0, 105.0, 0.5, key="pr_x")
    y = a.slider("Shot y (0 = left touchline)", 5.0, 75.0, 40.0, 0.5, key="pr_y")
    body = b.selectbox("Body part", ["Right Foot", "Left Foot", "Head", "Other"], key="pr_body")
    technique = b.selectbox("Technique", ["Normal", "Half Volley", "Volley", "Lob", "Diving Header", "Overhead Kick",
                                          "Backheel"], key="pr_tech")
    pattern = b.selectbox("Play pattern", ["Regular Play", "From Counter", "From Corner", "From Free Kick",
                                           "From Throw In"], key="pr_pattern")
    n_cone = c.slider("Defenders in shooting cone", 0, 6, 1, key="pr_cone")
    nearest = c.slider("Nearest defender distance (yd)", 0.5, 15.0, 3.0, 0.5, key="pr_near")
    gk_dist = c.slider("Goalkeeper distance from goal (yd)", 0.0, 12.0, 2.0, 0.5, key="pr_gk")
    flags = st.multiselect("Situation", ["under_pressure", "first_time", "one_on_one", "assist_cross",
                                         "assist_through_ball", "assist_cut_back"], default=["first_time"], key="pr_flags")
    gk_x = 120 - gk_dist
    row = {"x": x, "y": y, "distance": shot_distance(x, y), "angle": shot_angle(x, y), "body_part": body,
           "technique": technique, "shot_type": "Open Play", "play_pattern": pattern, "open_goal": 0,
           "aerial_won": 0, "follows_dribble": 0, "assisted": int(any(f.startswith("assist") for f in flags)),
           "assist_high": int("assist_cross" in flags), "assist_set_piece": 0, "ff_available": 1,
           "n_def_in_cone": n_cone, "n_att_in_cone": 0, "gk_in_cone": 1, "gk_dist_to_goal": gk_dist,
           "gk_dist_to_shooter": math.hypot(gk_x - x, 40 - y), "nearest_def_dist": nearest,
           "n_def_within_5": int(nearest <= 5)}
    for f in ["under_pressure", "first_time", "one_on_one", "assist_cross", "assist_through_ball", "assist_cut_back"]:
        row[f] = int(f in flags)
    df = pd.DataFrame([row])
    p = float(pred.predict(df)[0])
    g = pred.predict_gbm(df)
    l, r = st.columns([1, 1.3])
    l.metric("Neural xG (MLP)", f"{p:.3f}")
    if g is not None:
        l.metric("Gradient boosting xG", f"{float(g[0]):.3f}")
    l.caption(f"Distance {row['distance']:.1f} yd · visible angle {math.degrees(row['angle']):.1f}°. Trees react in "
              "steps, the MLP smoothly — both are fitted to the same features.")
    fig = vertical_half_pitch(height=420)
    fig.add_scatter(x=[y, 36, 44, y], y=[x, 120, 120, x], fill="toself", fillcolor=rgba(INK, 0.1),
                    line=dict(color=rgba(INK, 0.35)), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[y], y=[x], mode="markers", marker=dict(size=10 + 50 * math.sqrt(p), color=ORANGE, symbol="star"),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[40], y=[gk_x], mode="markers", marker=dict(size=12, color=AQUA, symbol="diamond"),
                    showlegend=False, hoverinfo="skip")
    r.plotly_chart(fig)
