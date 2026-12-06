"""
Uncertainty for the role-aware compatibility evaluation.

    python -m src.models.compatibility.bootstrap

The test set is small (12 target graphs), so point estimates can mislead.
We resample whole target graphs (match x team) with replacement and report
95 % intervals for ROC-AUC and for the AUC difference of every method versus
the pass-frequency baseline.
"""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from src.config import SEED
from src.models.compatibility.train_role_compat import OUT_DIR

METHODS = {
    "attack": ["pass_frequency", "cosine_similarity", "pair_history_attack", "explainable_chance_creation",
               "explainable_balanced", "logreg_tabular_attack", "mlp_no_message_passing_attack", "rgcn_attack",
               "individual_volume_attack"],
    "defence": ["pass_frequency", "cosine_similarity", "pair_history_defence", "explainable_defensive_solidity",
                "explainable_balanced", "logreg_tabular_defence", "mlp_no_message_passing_defence", "rgcn_defence",
                "individual_volume_defence"],
}


def run(n_boot=2000):
    df = pd.read_csv(OUT_DIR / "test_predictions.csv")
    with open(OUT_DIR / "metrics.json", "r", encoding="utf-8") as f:
        thr = json.load(f)["thresholds_training_median"]
    df["graph"] = df["match_id"].astype(str) + "|" + df["team"]
    graphs = df["graph"].unique()
    idx = {g: np.where(df["graph"].to_numpy() == g)[0] for g in graphs}
    rng = np.random.default_rng(SEED)
    out = {}
    for target, rate in [("attack", "attack_rate"), ("defence", "defence_rate")]:
        y = (df[rate] >= thr[target]).astype(int).to_numpy()
        boots = {m: [] for m in METHODS[target]}
        for _ in range(n_boot):
            s = np.concatenate([idx[g] for g in rng.choice(graphs, len(graphs), replace=True)])
            if y[s].min() == y[s].max():
                continue
            for m in METHODS[target]:
                boots[m].append(roc_auc_score(y[s], df[m].to_numpy()[s]))
        base = np.array(boots["pass_frequency"])
        out[target] = {}
        for m, vals in boots.items():
            vals = np.array(vals)
            diff = vals - base
            out[target][m] = {
                "auc": float(roc_auc_score(y, df[m])),
                "auc_ci95": [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))],
                "diff_vs_pass_frequency_ci95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
                "p_better_than_pass_frequency": float(np.mean(diff > 0)),
            }
    with open(OUT_DIR / "bootstrap_ci.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    for target, res in out.items():
        print(f"\n{target}: AUC [95% CI]  |  diff vs pass frequency [95% CI]")
        for m, r in res.items():
            print(f"  {m:<34}{r['auc']:.3f} [{r['auc_ci95'][0]:.3f}, {r['auc_ci95'][1]:.3f}]  "
                  f"{r['diff_vs_pass_frequency_ci95'][0]:+.3f} .. {r['diff_vs_pass_frequency_ci95'][1]:+.3f}")
    return out


if __name__ == "__main__":
    run()
