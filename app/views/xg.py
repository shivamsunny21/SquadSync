import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data_access as da
import ui
from src.config import PRIMARY_TEAM
from src.features.shot_features import shot_angle, shot_distance
from src.viz.pitch import ACCENT, BLUE, GOLD, MUTED, freeze_frame_figure, shot_map_figure, style_figure, vertical_half_pitch

MODEL_LABEL = {"logreg_distance_angle": "LogReg · distance+angle", "logreg_all_features": "LogReg · all features",
               "mlp": "Neural MLP (ours)", "statsbomb_xg_reference": "StatsBomb xG (reference)"}
MODEL_COLOR = {"logreg_distance_angle": MUTED, "logreg_all_features": BLUE, "mlp": ACCENT, "statsbomb_xg_reference": GOLD}


def render(ctx):
    st.subheader("Neural Expected Goals (xG)")
    ui.tags("nn")
    ui.plain(ctx, "xG is the probability that a shot becomes a goal, judged only from what is known when it is "
                  "taken: where it is from, how it is struck, the assist and where defenders and the goalkeeper stand.")
    m = da.xg("metrics.json")
    shots = da.xg("primary_shot_predictions.csv")
    sub = st.tabs(["Shot map & inspection", "Model performance", "Interactive model probe"])
    with sub[0]:
        shot_explorer(ctx, shots)
    with sub[1]:
        performance(ctx, m, shots)
    with sub[2]:
        probe(ctx)


def performance(ctx, m, shots):
    d = m["data"]
    st.caption(f"Training {d['train_shots']:,} shots from {d['train_matches']:,} matches · validation {d['val_shots']:,} · "
               f"test {d['test_shots']:,} (split by match) · external {d['external_shots']} shots: {d['external']}. "
               f"Penalties excluded from the model (assigned training conversion rate {d['penalty_conversion_rate']:.3f}).")
    rows = []
    for split, name in [("test", "Held-out matches (pool)"), ("ext", "Leverkusen 23/24 (unseen season)")]:
        for k, r in m["results"][split].items():
            row = {"Evaluation set": name, "Model": MODEL_LABEL[k], "ROC-AUC": r["roc_auc"], "Log loss": r["log_loss"],
                   "Brier": r["brier"], "ECE": r["ece"], "Mean xG": r["mean_pred"], "Goal rate": r["goal_rate"]}
            if split == "ext":
                ci = m["results"]["ext_bootstrap_ci95"][k]
                row["AUC 95% CI"] = ui.fmt_ci(ci["roc_auc"])
            rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True,
                 column_config={c: st.column_config.NumberColumn(format="%.4f") for c in
                                ["ROC-AUC", "Log loss", "Brier", "ECE", "Mean xG", "Goal rate"]})
    s = m["results"]["mlp_seed_summary"]
    st.caption(f"MLP across 5 seeds: test AUC {s['test_roc_auc']['mean']:.4f} ± {s['test_roc_auc']['std']:.4f}, "
               f"external AUC {s['ext_roc_auc']['mean']:.4f} ± {s['ext_roc_auc']['std']:.4f}. Deployed seed chosen by "
               f"validation log loss. StatsBomb xG is a commercial model shown for reference only — never an input.")

    a, b = st.columns(2)
    with a:
        fig = go.Figure()
        for k, c in m["calibration"]["ext"].items():
            fig.add_scatter(x=c["mean_predicted"], y=c["fraction_goals"], mode="lines+markers", name=MODEL_LABEL[k],
                            line=dict(color=MODEL_COLOR[k]))
        fig.add_scatter(x=[0, 0.8], y=[0, 0.8], mode="lines", line=dict(dash="dot", color="#666"), name="perfect")
        fig.update_layout(title="Calibration on Leverkusen 23/24 (decile bins)", xaxis_title="predicted xG",
                          yaxis_title="observed goal rate")
        st.plotly_chart(style_figure(fig, 380))
    with b:
        hist = da.xg("training_history.csv")
        fig = go.Figure()
        for seed, h in hist.groupby("seed"):
            fig.add_scatter(x=h["epoch"], y=h["train_loss"], mode="lines", line=dict(color=BLUE, width=1),
                            name="train", legendgroup="t", showlegend=bool(seed == 42))
            fig.add_scatter(x=h["epoch"], y=h["val_loss"], mode="lines", line=dict(color=GOLD, width=1),
                            name="validation", legendgroup="v", showlegend=bool(seed == 42))
        fig.update_layout(title="MLP training / validation loss (5 seeds, early stopping)", xaxis_title="epoch",
                          yaxis_title="BCE")
        st.plotly_chart(style_figure(fig, 380))
    a, b = st.columns(2)
    with a:
        ns = shots[shots["shot_type"] != "Penalty"]
        fig = go.Figure()
        fig.add_histogram(x=ns.loc[ns["goal"] == 0, "xg_mlp"], name="no goal", marker_color=BLUE, opacity=0.7,
                          histnorm="probability density", nbinsx=40)
        fig.add_histogram(x=ns.loc[ns["goal"] == 1, "xg_mlp"], name="goal", marker_color=GOLD, opacity=0.7,
                          histnorm="probability density", nbinsx=40)
        fig.update_layout(barmode="overlay", title="Neural xG distribution by outcome (Leverkusen 23/24)",
                          xaxis_title="predicted xG")
        st.plotly_chart(style_figure(fig, 360))
    with b:
        imp = da.xg("permutation_importance.csv").head(12)
        fig = go.Figure(go.Bar(x=imp["log_loss_increase"], y=imp["feature"], orientation="h", marker_color=ACCENT))
        fig.update_layout(title="Permutation importance (log-loss increase, test set)", yaxis=dict(autorange="reversed"))
        st.plotly_chart(style_figure(fig, 360))
    ui.evidence(["The MLP and the full-feature logistic regression are statistically tied (overlapping intervals; the MLP "
                 "has marginally higher AUC, the logistic regression marginally lower external log loss). Both clearly "
                 "beat the distance+angle baseline, so the freeze-frame and assist features add real signal. "
                 "StatsBomb's commercial model (richer inputs) remains a little better — an honest upper reference."])
    ui.limitation("External evaluation uses ~900 shots (~110 goals) — note the wide bootstrap intervals. "
                  "Freeze frames show visible players only; off-camera defenders are missing.")


def shot_explorer(ctx, shots):
    m = da.match_options()
    c1, c2, c3 = st.columns([2.3, 1.3, 1])
    label = c1.selectbox("Match", ["Whole season"] + m["label"].tolist(), key="xg_match")
    teams = [PRIMARY_TEAM, "Opponents"]
    team_sel = c2.radio("Shots by", teams, horizontal=True, key="xg_team")
    xg_col = c3.selectbox("Size by", ["xg_mlp", "statsbomb_xg", "xg_logreg"],
                          format_func={"xg_mlp": "Neural xG", "statsbomb_xg": "StatsBomb xG", "xg_logreg": "LogReg xG"}.get,
                          key="xg_size")
    s = shots.copy()
    if label != "Whole season":
        s = s[s["match_id"] == int(m.loc[m["label"] == label, "match_id"].iloc[0])]
    s = s[s["team"] == PRIMARY_TEAM] if team_sel == PRIMARY_TEAM else s[s["team"] != PRIMARY_TEAM]
    s = s.reset_index(drop=True)

    k = st.columns(4)
    k[0].metric("Shots", len(s))
    k[1].metric("Goals", int(s["goal"].sum()))
    k[2].metric("Neural xG", f"{s['xg_mlp'].sum():.2f}")
    k[3].metric("StatsBomb xG", f"{s['statsbomb_xg'].sum():.2f}")

    left, right = st.columns([1.35, 1])
    with left:
        options = [f"{r.minute}' {r.player} · {r.post_outcome} · xG {r.xg_mlp:.2f}" for r in s.itertuples()]
        pick = st.selectbox("Inspect shot", ["—"] + options, key="xg_pick")
        sel = s.iloc[options.index(pick)] if pick != "—" else None
        st.plotly_chart(shot_map_figure(s, xg_col=xg_col, selected=sel,
                                        title=f"{team_sel} · {label if label != 'Whole season' else 'Season 2023/24'}"))
    with right:
        if sel is None:
            st.markdown("**Top players by neural xG**")
            top = (s.groupby("player").agg(shots=("goal", "size"), goals=("goal", "sum"), xg=("xg_mlp", "sum"),
                                           sb_xg=("statsbomb_xg", "sum")).sort_values("xg", ascending=False).head(12))
            top["goals − xG"] = top["goals"] - top["xg"]
            st.dataframe(top.reset_index(), hide_index=True,
                         column_config={c: st.column_config.NumberColumn(format="%.2f") for c in ["xg", "sb_xg", "goals − xG"]})
        else:
            ff = da.csv("shot_freeze_frames.csv")
            frame = ff[ff["shot_id"] == sel["shot_id"]]
            st.plotly_chart(freeze_frame_figure(sel, frame))
            a, b, c = st.columns(3)
            a.metric("Neural xG", f"{sel['xg_mlp']:.3f}")
            b.metric("LogReg xG", f"{sel['xg_logreg']:.3f}")
            c.metric("StatsBomb xG", f"{sel['statsbomb_xg']:.3f}")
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
    st.markdown("Move the inputs to see how the trained MLP responds. This queries the saved model with a "
                "hand-specified situation (an inference probe — it is not training data).")
    pred = da.xg_predictor()
    a, b, c = st.columns(3)
    x = a.slider("Shot x (yards from own goal line)", 80.0, 119.0, 105.0, 0.5)
    y = a.slider("Shot y (0 = left touchline)", 5.0, 75.0, 40.0, 0.5)
    body = b.selectbox("Body part", ["Right Foot", "Left Foot", "Head", "Other"])
    technique = b.selectbox("Technique", ["Normal", "Half Volley", "Volley", "Lob", "Diving Header", "Overhead Kick", "Backheel"])
    pattern = b.selectbox("Play pattern", ["Regular Play", "From Counter", "From Corner", "From Free Kick", "From Throw In"])
    n_cone = c.slider("Defenders in shooting cone", 0, 6, 1)
    nearest = c.slider("Nearest defender distance (yd)", 0.5, 15.0, 3.0, 0.5)
    gk_dist = c.slider("Goalkeeper distance from goal (yd)", 0.0, 12.0, 2.0, 0.5)
    flags = st.multiselect("Situation", ["under_pressure", "first_time", "one_on_one", "assist_cross",
                                         "assist_through_ball", "assist_cut_back"], default=["first_time"])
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
    p = float(pred.predict(pd.DataFrame([row]))[0])
    l, r = st.columns([1, 1.3])
    l.metric("Neural xG", f"{p:.3f}")
    l.caption(f"Distance {row['distance']:.1f} yd · visible angle {math.degrees(row['angle']):.1f}°")
    fig = vertical_half_pitch(height=420)
    fig.add_scatter(x=[y, 36, 44, y], y=[x, 120, 120, x], fill="toself", fillcolor="rgba(245,197,66,0.15)",
                    line=dict(color="rgba(245,197,66,0.4)"), hoverinfo="skip", showlegend=False)
    fig.add_scatter(x=[y], y=[x], mode="markers", marker=dict(size=10 + 50 * math.sqrt(p), color=GOLD, symbol="star"),
                    showlegend=False, hoverinfo="skip")
    fig.add_scatter(x=[40], y=[gk_x], mode="markers", marker=dict(size=12, color="#c084fc", symbol="diamond"),
                    showlegend=False, hoverinfo="skip")
    r.plotly_chart(fig)
