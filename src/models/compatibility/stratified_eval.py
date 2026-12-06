"""
Within-team (stratified) evaluation of the role-aware compatibility experiment.

    python -m src.models.compatibility.stratified_eval

Why this exists (audit, 2026-12-06)
-----------------------------------
The headline AUCs in metrics.json / bootstrap_ci.json pool the pairs of all
12 test graphs. The test graphs mix two very different populations:

  * Bayer Leverkusen pairs - long shared history, high joint xG-chain rates
  * opponent pairs         - each opponent appears in only 2 matches (both
                              against Leverkusen), so history is thin

A score that merely separates "Leverkusen pair" from "opponent pair" therefore
earns pooled AUC without ranking partnerships at all. This script measures
that confound and reports the fairer comparisons:

  team_indicator_auc  AUC of the flag "pair belongs to the primary team"
  within_graph        mean AUC computed inside each target graph (same team,
                      same match), with a 95 % CI from resampling graphs
  primary_team_only / opponents_only   pooled AUC inside each population

It also adds the individual-volume baseline (product of the two players' own
involvement rates). If a "compatibility" score cannot beat it, the score is
mostly measuring how often each player is involved, not how well they combine.

Reads only artifacts produced by train_role_compat.py; trains nothing.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import PRIMARY_TEAM, SEED
from src.models.compatibility.bootstrap import METHODS as POOLED_METHODS
from src.models.compatibility.train_role_compat import OUT_DIR

VOLUME = {"attack": "individual_volume_attack", "defence": "individual_volume_defence"}
METHODS = {t: list(dict.fromkeys(POOLED_METHODS[t] + [VOLUME[t]])) for t in POOLED_METHODS}
RATE = {"attack": "attack_rate", "defence": "defence_rate"}


def _auc(y, s):
    mask = ~np.isnan(s)
    y, s = y[mask], s[mask]
    if len(y) < 2 or y.min() == y.max():
        return np.nan
    return float(roc_auc_score(y, s))


def _ci(vals):
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def evaluate(df, thresholds, n_boot=2000, seed=SEED):
    """Stratified metrics for both targets. df = test_predictions.csv."""
    df = df.copy()
    df["graph"] = df["match_id"].astype(str) + "|" + df["team"]
    primary = (df["team"] == PRIMARY_TEAM).to_numpy()
    graphs = df["graph"].unique()
    graph_idx = {g: np.where(df["graph"].to_numpy() == g)[0] for g in graphs}
    rng = np.random.default_rng(seed)

    out = {"primary_team": PRIMARY_TEAM, "n_graphs": int(len(graphs)), "targets": {}}
    for target in ("attack", "defence"):
        y = (df[RATE[target]] >= thresholds[target]).astype(int).to_numpy()
        usable = [g for g in graphs if y[graph_idx[g]].min() != y[graph_idx[g]].max()]

        res = {
            "positive_rate": {"primary_team": float(y[primary].mean()), "opponents": float(y[~primary].mean())},
            "observed_history_share": {"primary_team": float(df.loc[primary, "observed"].mean()),
                                       "opponents": float(df.loc[~primary, "observed"].mean())},
            "team_indicator_auc": _auc(y, primary.astype(float)),
            "n_graphs_with_both_classes": len(usable),
            "methods": {},
        }

        # per-graph AUCs, then bootstrap over graphs (paired across methods)
        per_graph = {m: np.array([_auc(y[graph_idx[g]], df[m].to_numpy(float)[graph_idx[g]]) for g in usable])
                     for m in METHODS[target]}
        boot_idx = [rng.integers(0, len(usable), len(usable)) for _ in range(n_boot)]

        def boot_mean(v):
            return np.array([np.nanmean(v[b]) for b in boot_idx])

        base_pf = boot_mean(per_graph["pass_frequency"])
        base_vol = boot_mean(per_graph[VOLUME[target]])
        for m in METHODS[target]:
            s = df[m].to_numpy(float)
            bm = boot_mean(per_graph[m])
            res["methods"][m] = {
                "pooled_auc": _auc(y, s),
                "within_graph_auc": float(np.nanmean(per_graph[m])),
                "within_graph_auc_ci95": _ci(bm),
                "within_graph_diff_vs_pass_frequency_ci95": _ci(bm - base_pf),
                "within_graph_diff_vs_individual_volume_ci95": _ci(bm - base_vol),
                "primary_team_only_auc": _auc(y[primary], s[primary]),
                "opponents_only_auc": _auc(y[~primary], s[~primary]),
            }
        out["targets"][target] = res
    return out


def run(n_boot=2000):
    df = pd.read_csv(OUT_DIR / "test_predictions.csv")
    with open(OUT_DIR / "metrics.json", "r", encoding="utf-8") as f:
        thr = json.load(f)["thresholds_training_median"]
    out = evaluate(df, thr, n_boot=n_boot)
    with open(OUT_DIR / "stratified_metrics.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)

    for target, res in out["targets"].items():
        print(f"\n{target.upper()}  (team-indicator AUC {res['team_indicator_auc']:.3f}; "
              f"positive rate {res['positive_rate']['primary_team']:.2f} primary vs "
              f"{res['positive_rate']['opponents']:.2f} opponents)")
        print(f"  {'method':<34}{'pooled':>7}{'within':>8}  {'within 95% CI':<16}"
              f"{'vs volume 95% CI':<18}{'primary':>8}{'opp.':>7}")
        for m, r in res["methods"].items():
            ci, dv = r["within_graph_auc_ci95"], r["within_graph_diff_vs_individual_volume_ci95"]
            print(f"  {m:<34}{r['pooled_auc']:>7.3f}{r['within_graph_auc']:>8.3f}  "
                  f"[{ci[0]:.3f}, {ci[1]:.3f}]  [{dv[0]:+.3f}, {dv[1]:+.3f}]  "
                  f"{r['primary_team_only_auc']:>7.3f}{r['opponents_only_auc']:>7.3f}")
    print(f"\nSaved {OUT_DIR / 'stratified_metrics.json'}")
    return out


if __name__ == "__main__":
    run()
