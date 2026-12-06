"""
Pair SYNERGY: joint involvement beyond what the two players' individual
involvement predicts (added 2026-12-06).

    python -m src.models.compatibility.synergy

Why
---
The audit showed that "who is jointly involved in chances / regains" is
largely explained by individual volume: two busy players are often involved
together simply because each is involved a lot. A chemistry measure should
ask whether a pair combines MORE than that.

Model (both targets, per 90 shared minutes)
-------------------------------------------
    expected joint rate   E_uv = c_team * r_u * r_v          (independence)
    observed joint rate   J_uv = joint involvement / shared minutes * 90
    credibility rate      R_uv = (J_uv * m + E_uv * k) / (m + k)
    synergy (lift)        S_uv = R_uv / E_uv                  (1 = as expected)

  r_u      the player's own rate per 90 (xG-chain for attack, regain
           involvements for defence) from the same profiles used everywhere
  c_team   fitted on the team's OWN historical pairs so that expected and
           observed joint involvement agree in total:
           c = sum(joint involvement) / sum(r_u * r_v * m / 90)
  m        the pair's historical shared minutes
  k = 270  prior minutes (three full matches); the same reliability rule as
           the explainable score (reliability = m / (m + 270)). Fixed a priori,
           not tuned; other k values are reported as a sensitivity check.

R_uv is the "volume x synergy" forecast: with no shared history it equals the
volume-only expectation, with a long shared history it approaches the pair's
own rate. Every input comes from matches strictly before the target match
(the same history as train_role_compat.py), so the evaluation has the same
leakage controls.

Evaluation (test target matches of train_role_compat.py)
--------------------------------------------------------
  * within-team AUC of R_uv and of S_uv vs individual volume and pair history,
    graph-bootstrap CIs (same protocol as stratified_eval.py)
  * persistence: does a pair's historical synergy predict its synergy in the
    target match? (Spearman, pairs with >= 270 shared minutes of history)

Outputs (ARTIFACTS_DIR/compatibility/):
  synergy_metrics.json, synergy_test_scores.csv, season_synergy.csv
"""

import itertools
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.config import ARTIFACTS_DIR, SEED
from src.models.compatibility.data import MIN_OBSERVED_SHARED, InteractionData

OUT_DIR = ARTIFACTS_DIR / "compatibility"
PRIOR_MINUTES = 270.0
SENSITIVITY_K = [90.0, 270.0, 810.0]
TARGETS = {
    "attack": {"rate": "xg_chain_p90", "joint": "xg_chain_together", "volume": "individual_volume_attack",
               "history": "pair_history_attack", "label": "attack_rate"},
    "defence": {"rate": "regain_involvements_p90", "joint": "regains_together", "volume": "individual_volume_defence",
                "history": "pair_history_defence", "label": "defence_rate"},
}


def credibility_rate(j, m, e, k=PRIOR_MINUTES):
    """(J*m + E*k) / (m + k): pair history shrunk towards the independence expectation."""
    return (j * m + e * k) / (m + k)


def synergy_lift(j, m, e, k=PRIOR_MINUTES):
    """Shrunk observed / expected joint rate; NaN when nothing is expected (E = 0)."""
    e = np.asarray(e, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(e > 0, credibility_rate(j, m, e, k) / e, np.nan)


def team_scale(pairs):
    """c = sum(joint) / sum(r_u r_v m / 90) over a team's historical pairs (rows: joint, r_u, r_v, m)."""
    den = sum(r_u * r_v * m / 90.0 for _, r_u, r_v, m in pairs)
    num = sum(j for j, _, _, _ in pairs)
    return num / den if den > 0 else np.nan


def _rates(prof, pid, col):
    if pid in prof.index and prof.loc[pid, "profile_reliable"]:
        return float(prof.loc[pid, col])
    return 0.0


def _historical_pairs(data, prof, team, matches, target):
    players = sorted(set().union(*[data.match_players[(h, team)] for h in matches])) if matches else []
    rows = []
    for a, b in itertools.combinations(players, 2):
        obs = data.pair_observed(matches, a, b)
        m = obs.get("shared_minutes", 0.0)
        if m <= 0:
            continue
        rows.append((obs.get(TARGETS[target]["joint"], 0.0), _rates(prof, a, TARGETS[target]["rate"]),
                     _rates(prof, b, TARGETS[target]["rate"]), m))
    return rows


# ---------------------------------------------------------------------------
# Evaluation on the rolling-forecast test set
# ---------------------------------------------------------------------------

def _auc(y, s):
    mask = ~np.isnan(s)
    y, s = y[mask], s[mask]
    if len(y) < 2 or y.min() == y.max():
        return np.nan
    return float(roc_auc_score(y, s))


def _ci(v):
    v = np.asarray(v)[~np.isnan(v)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) else [np.nan, np.nan]


def within_team(df, y, methods, baselines, n_boot=2000, seed=SEED):
    graphs = df["graph"].unique()
    idx = {g: np.where(df["graph"].to_numpy() == g)[0] for g in graphs}
    usable = [g for g in graphs if y[idx[g]].min() != y[idx[g]].max()]
    per = {m: np.array([_auc(y[idx[g]], df[m].to_numpy(float)[idx[g]]) for g in usable]) for m in methods}
    rng = np.random.default_rng(seed)
    boots = [rng.integers(0, len(usable), len(usable)) for _ in range(n_boot)]
    bmean = {m: np.array([np.nanmean(per[m][b]) for b in boots]) for m in methods}
    out = {}
    for m in methods:
        out[m] = {"within_graph_auc": float(np.nanmean(per[m])), "within_graph_auc_ci95": _ci(bmean[m])}
        for name, base in baselines.items():
            out[m][f"diff_vs_{name}_ci95"] = _ci(bmean[m] - bmean[base])
    return out, len(usable)


def evaluate(data=None):
    data = data or InteractionData()
    df = pd.read_csv(OUT_DIR / "test_predictions.csv")
    with open(OUT_DIR / "metrics.json", "r", encoding="utf-8") as f:
        thr = json.load(f)["thresholds_training_median"]
    df["graph"] = df["match_id"].astype(str) + "|" + df["team"]

    ordered = data.matches["match_id"].tolist()
    prof_cache, scale = {}, {}
    for (m, team), _ in df.groupby(["match_id", "team"]):
        if m not in prof_cache:
            prof_cache[m] = data.profiles([x for x in ordered if data.order[x] < data.order[m]])
        hist = data.history(team, m)
        for target in TARGETS:
            scale[(m, team, target)] = team_scale(_historical_pairs(data, prof_cache[m], team, hist, target))

    # target-match observed lift (for the persistence check): joint rate in the target match / E
    out = {"prior_minutes": PRIOR_MINUTES, "n_pairs": int(len(df)), "targets": {}}
    for target, t in TARGETS.items():
        c = np.array([scale[(m, team, target)] for m, team in zip(df["match_id"], df["team"])])
        e = c * df[t["volume"]].to_numpy(float)
        j, mins = df[t["history"]].to_numpy(float), df["hist_shared_minutes"].to_numpy(float)
        df[f"expected_{target}"] = e
        df[f"synergy_volume_{target}"] = credibility_rate(j, mins, e)
        df[f"synergy_lift_{target}"] = synergy_lift(j, mins, e)
        for k in SENSITIVITY_K:
            df[f"synergy_volume_{target}_k{int(k)}"] = credibility_rate(j, mins, e, k)

        y = (df[t["label"]] >= thr[target]).astype(int).to_numpy()
        methods = [t["volume"], t["history"], f"synergy_volume_{target}", f"synergy_lift_{target}"] + \
                  [f"synergy_volume_{target}_k{int(k)}" for k in SENSITIVITY_K if k != PRIOR_MINUTES]
        res, n_graphs = within_team(df, y, methods, {"individual_volume": t["volume"], "pair_history": t["history"]})

        # persistence: historical lift vs target-match lift, pairs with a real shared history
        with np.errstate(divide="ignore", invalid="ignore"):
            target_lift = np.where(e > 0, df[t["label"]].to_numpy(float) / e, np.nan)
        keep = (mins >= PRIOR_MINUTES) & np.isfinite(target_lift) & np.isfinite(df[f"synergy_lift_{target}"])
        rho = spearmanr(df.loc[keep, f"synergy_lift_{target}"], target_lift[keep]).statistic if keep.sum() > 10 else np.nan
        rng = np.random.default_rng(SEED)
        sub = df.loc[keep, ["graph", f"synergy_lift_{target}"]].assign(t=target_lift[keep])
        g_ids = sub["graph"].unique()
        groups = {g: sub[sub["graph"] == g] for g in g_ids}
        boots = []
        for _ in range(1000):
            s = pd.concat([groups[g] for g in rng.choice(g_ids, len(g_ids))])
            boots.append(spearmanr(s[f"synergy_lift_{target}"], s["t"]).statistic)
        out["targets"][target] = {
            "n_graphs": n_graphs, "threshold": thr[target],
            "team_scale_median": float(np.nanmedian(c)),
            "methods": res,
            "persistence": {"n_pairs": int(keep.sum()), "spearman": float(rho), "spearman_ci95": _ci(boots)},
        }
    df.drop(columns=["graph"]).to_csv(OUT_DIR / "synergy_test_scores.csv", index=False)
    return out


# ---------------------------------------------------------------------------
# Season-level descriptive synergy (dashboard)
# ---------------------------------------------------------------------------

def season_table(data=None, min_shared=MIN_OBSERVED_SHARED):
    data = data or InteractionData()
    prof = data.profiles(data.matches["match_id"].tolist())
    rows = []
    for team, team_ms in data.team_matches.items():
        players = sorted(set().union(*[data.match_players[(m, team)] for m in team_ms]))
        obs = {(a, b): data.pair_observed(team_ms, a, b) for a, b in itertools.combinations(players, 2)}
        for target, t in TARGETS.items():
            hist = [(o.get(t["joint"], 0.0), _rates(prof, a, t["rate"]), _rates(prof, b, t["rate"]),
                     o.get("shared_minutes", 0.0)) for (a, b), o in obs.items() if o.get("shared_minutes", 0) > 0]
            c = team_scale(hist)
            for (a, b), o in obs.items():
                m = o.get("shared_minutes", 0.0)
                if m < min_shared:
                    continue
                j = o.get(t["joint"], 0.0) * 90.0 / m
                e = c * _rates(prof, a, t["rate"]) * _rates(prof, b, t["rate"])
                rows.append({"team": team, "player_u_id": a, "player_v_id": b, "player_u": data.names[a],
                             "player_v": data.names[b], "target": target, "shared_minutes": round(m, 1),
                             "matches_together": o.get("matches_together", 0),
                             "observed_p90": j, "expected_p90": e,
                             "synergy": float(synergy_lift(j, m, e)) if e > 0 else np.nan,
                             "reliability": m / (m + PRIOR_MINUTES)})
    out = pd.DataFrame(rows)
    wide = out.pivot_table(index=["team", "player_u_id", "player_v_id", "player_u", "player_v", "shared_minutes",
                                  "matches_together", "reliability"],
                           columns="target", values=["observed_p90", "expected_p90", "synergy"]).reset_index()
    wide.columns = ["_".join(c for c in col if c) if isinstance(col, tuple) else col for col in wide.columns]
    wide.to_csv(OUT_DIR / "season_synergy.csv", index=False)
    return wide


def run():
    data = InteractionData()
    res = evaluate(data)
    with open(OUT_DIR / "synergy_metrics.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    for target, r in res["targets"].items():
        print(f"\n{target.upper()} ({r['n_graphs']} test graphs, team scale median {r['team_scale_median']:.3g})")
        for m, v in r["methods"].items():
            ci = v["within_graph_auc_ci95"]
            dv, dh = v["diff_vs_individual_volume_ci95"], v["diff_vs_pair_history_ci95"]
            print(f"  {m:<36} within {v['within_graph_auc']:.3f} [{ci[0]:.3f}, {ci[1]:.3f}]  "
                  f"vs volume [{dv[0]:+.3f}, {dv[1]:+.3f}]  vs history [{dh[0]:+.3f}, {dh[1]:+.3f}]")
        p = r["persistence"]
        lo, hi = p["spearman_ci95"]
        print(f"  persistence of synergy: Spearman {p['spearman']:.3f} [{lo:.3f}, {hi:.3f}] over {p['n_pairs']} pairs")
    table = season_table(data)
    print(f"\nSaved synergy_metrics.json, synergy_test_scores.csv, season_synergy.csv ({len(table)} pairs)")
    return res


if __name__ == "__main__":
    run()
