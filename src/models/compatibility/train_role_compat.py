"""
Role-aware compatibility: rolling pre-match forecasting experiment.

    python -m src.models.compatibility.train_role_compat

Question: using ONLY matches played BEFORE a target match, can we predict
which teammate pairs will be jointly involved in
  (a) chance creation  - pair xG-chain per 90 shared minutes: the xG of
                          possessions ending in a shot in which BOTH players
                          had an on-ball action (credits creator + runner
                          partnerships even with few direct passes), and
  (b) defensive regains - joint defensive actions in opponent possessions that
                          end in an open-play regain, per 90 shared minutes?

Leakage controls:
  * every input (profiles, relation graph, pair history, percentile pools) is
    computed from matches strictly before the target match;
  * targets come only from the target match;
  * split by target match in date order, proportions 22 : 6 : 6
    (src/models/splits.py: exactly 22 / 6 / 6 for the 34-match default
    dataset; a match date is never split); binary thresholds are TRAINING medians;
  * explainable-score weights are fixed a priori (not fitted).

Compared methods (identical test pairs):
  pass_frequency       historical completed passes between the pair / 90
  cosine_similarity    profile similarity (the existing similarity idea)
  individual_volume    product of each player's own involvement rate
  pair_history         the pair's own historical joint-involvement rate
  explainable_*        experimental compatibility score (+ components)
  logreg_tabular       logistic regression on the same inputs as the GNN
  rgcn / mlp_no_message_passing   relational GNN and its ablation
"""

import argparse
import itertools
import json
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn

from src.config import FIGURES_DIR, PRIMARY_LABEL, PROCESSED_DIR, SEED, ensure_dirs, ARTIFACTS_DIR
from src.models.splits import chronological_match_split
from src.data.event_tables import COARSE_GROUP, POSITION_INFO
from src.models.compatibility.data import (
    AXIS_NAMES, DIRECTED_RELATIONS, JOINT_RELATIONS, MIN_OBSERVED_SHARED,
    PER90_STATS, InteractionData,
)
from src.models.compatibility.rgcn import RGCNCompatibility
from src.models.compatibility.score import (
    COMPONENTS, OBJECTIVE_WEIGHTS, ObservedReference, combine, observed_metrics, pair_components,
)
from src.models.gnn.gcn import set_seed

OUT_DIR = ARTIFACTS_DIR / "compatibility"
MIN_NODE_MINUTES = 10.0
MIN_TARGET_SHARED = 30.0
COARSE = ["GK", "DEF", "MID", "ATT"]

NODE_STATS = [f"{s}_p90" for s in PER90_STATS] + ["pass_completion", "def_actions_p90", "avg_x", "avg_y"] + AXIS_NAMES
NODE_FEATURES = NODE_STATS + ["profile_missing", "pos_x", "pos_y"] + [f"grp_{g}" for g in COARSE] + \
    ["minutes_share", "started", "log_hist_minutes"]
EDGE_FEATURES = [f"{r}_sum" for r in DIRECTED_RELATIONS] + [f"{r}_asym" for r in DIRECTED_RELATIONS] + JOINT_RELATIONS
PAIR_FEATURES = ["shared_share", "had_history", "log_matches_together"]
N_RELATIONS = 2 * len(DIRECTED_RELATIONS) + len(JOINT_RELATIONS)


@dataclass
class Sample:
    team: str
    match_id: int
    date: str
    split: str
    node_ids: list
    coarse: list
    x_raw: np.ndarray
    adj: np.ndarray
    pairs: np.ndarray
    edge_feat: np.ndarray
    pair_feat: np.ndarray
    attack_rate: np.ndarray
    defence_rate: np.ndarray
    observed: np.ndarray
    extra: pd.DataFrame = field(default=None)


# ---------------------------------------------------------------------------
# Sample construction
# ---------------------------------------------------------------------------

def _node_row(prof, pid, pos_xy, minutes_share, started):
    group, px, py = pos_xy
    coarse = COARSE_GROUP.get(group, "MID")
    reliable = pid in prof.index and bool(prof.loc[pid, "profile_reliable"])
    row = {f: (float(prof.loc[pid, f]) if reliable else np.nan) for f in NODE_STATS}
    row.update({"profile_missing": float(not reliable), "pos_x": px / 120, "pos_y": py / 80,
                "minutes_share": minutes_share, "started": float(started),
                "log_hist_minutes": np.log1p(prof.loc[pid, "minutes"]) / 8 if pid in prof.index else 0.0})
    for g in COARSE:
        row[f"grp_{g}"] = float(coarse == g)
    return row, coarse


def _relations(obs_by_pair, n, index):
    """Relation tensor [R, N, N] (log1p per-90 rates) and per-pair edge features."""
    adj = np.zeros((N_RELATIONS, n, n), dtype=np.float32)
    edge = {}
    for (a, b), obs in obs_by_pair.items():
        i, j = index[a], index[b]
        sh = obs.get("shared_minutes", 0.0)
        if sh < MIN_TARGET_SHARED:
            edge[(a, b)] = np.zeros(len(EDGE_FEATURES), dtype=np.float32)
            continue
        f = 90.0 / sh
        feats_sum, feats_asym = [], []
        for r_i, rel in enumerate(DIRECTED_RELATIONS):
            uv = np.log1p(obs.get(f"{rel}_uv", 0.0) * f)   # a -> b (a < b)
            vu = np.log1p(obs.get(f"{rel}_vu", 0.0) * f)
            adj[2 * r_i, i, j], adj[2 * r_i, j, i] = uv, vu          # outgoing
            adj[2 * r_i + 1, j, i], adj[2 * r_i + 1, i, j] = uv, vu  # incoming
            feats_sum.append(uv + vu)
            feats_asym.append(abs(uv - vu))
        joint = []
        for k, rel in enumerate(JOINT_RELATIONS):
            val = np.log1p(obs.get(rel, 0.0) * f)
            adj[2 * len(DIRECTED_RELATIONS) + k, i, j] = adj[2 * len(DIRECTED_RELATIONS) + k, j, i] = val
            joint.append(val)
        edge[(a, b)] = np.array(feats_sum + feats_asym + joint, dtype=np.float32)
    # soft row normalisation (keeps magnitude information for sparse rows)
    adj = adj / (adj.sum(axis=2, keepdims=True) + 1.0)
    return adj, edge


def _explainable_and_baselines(data, prof, pool_stats, team_hist, u, v, obs, reference):
    pu = prof.loc[u] if u in prof.index else None
    pv = prof.loc[v] if v in prof.index else None
    neutral = pd.Series({a: 0.5 for a in AXIS_NAMES} | {"avg_x": 60.0, "avg_y": 40.0})
    pu_ = pu if pu is not None and pu["profile_reliable"] else neutral
    pv_ = pv if pv is not None and pv["profile_reliable"] else neutral
    om = observed_metrics(obs)
    comps, details = pair_components(pu_, pv_, om, reference)
    out = {f"comp_{k}": (np.nan if v_ is None else v_) for k, v_ in comps.items()}
    for obj in OBJECTIVE_WEIGHTS:
        out[f"explainable_{obj}"] = combine(comps, obj)

    # simple baselines
    out["pass_frequency"] = om["passes_between_p90"] if om else 0.0
    if pu is not None and pv is not None and pu["profile_reliable"] and pv["profile_reliable"]:
        zu = (pu[pool_stats.index].astype(float) - pool_stats["mean"]) / pool_stats["std"]
        zv = (pv[pool_stats.index].astype(float) - pool_stats["mean"]) / pool_stats["std"]
        zu, zv = zu.fillna(0).to_numpy(), zv.fillna(0).to_numpy()
        out["cosine_similarity"] = float(zu @ zv / (np.linalg.norm(zu) * np.linalg.norm(zv) + 1e-9))
        out["individual_volume_attack"] = float(pu["xg_chain_p90"] * pv["xg_chain_p90"])
        out["individual_volume_defence"] = float(pu["regain_involvements_p90"] * pv["regain_involvements_p90"])
    else:
        out["cosine_similarity"] = 0.0
        out["individual_volume_attack"] = 0.0
        out["individual_volume_defence"] = 0.0
    out["pair_history_attack"] = om["xg_chain_together_p90"] if om else 0.0
    out["pair_history_defence"] = om["regains_together_p90"] if om else 0.0
    out["hist_shared_minutes"] = om["shared_minutes"] if om else 0.0
    return out


def build_samples(data):
    ordered = data.matches["match_id"].tolist()
    train_ids, val_ids, _ = chronological_match_split(data.matches)
    train_ids, val_ids = set(train_ids), set(val_ids)
    split_of = {m: ("train" if m in train_ids else "val" if m in val_ids else "test") for m in ordered}
    profile_cache = {}
    samples = []
    for team, team_ms in data.team_matches.items():
        for m in team_ms:
            team_hist = data.history(team, m)
            if not team_hist:
                continue
            all_hist = tuple(x for x in ordered if data.order[x] < data.order[m])
            if all_hist not in profile_cache:
                prof = data.profiles(list(all_hist))
                pool = prof[prof["profile_reliable"]]
                stats = pd.DataFrame({"mean": pool[NODE_STATS[:-len(AXIS_NAMES)]].mean(),
                                      "std": pool[NODE_STATS[:-len(AXIS_NAMES)]].std().replace(0, 1)})
                profile_cache[all_hist] = (prof, stats)
            prof, pool_stats = profile_cache[all_hist]

            # observed-reference distribution over this team's historical pairs
            hist_players = sorted(set().union(*[data.match_players[(h, team)] for h in team_hist]))
            ref_rows = [observed_metrics(data.pair_observed(team_hist, a, b))
                        for a, b in itertools.combinations(hist_players, 2)]
            reference = ObservedReference(ref_rows)

            mm = data.match_minutes[m]
            nodes = sorted(p for p in data.match_players[(m, team)] if data.minutes.get((m, p), 0) >= MIN_NODE_MINUTES)
            index = {p: i for i, p in enumerate(nodes)}
            rows, coarse = [], []
            for p in nodes:
                px, py, pos = data.nominal_xy(m, p)
                grp = POSITION_INFO.get(pos, ("MID",))[0]
                r, c = _node_row(prof, p, (grp, px, py), min(1.0, data.minutes[(m, p)] / mm), (m, p) in data.started)
                rows.append(r)
                coarse.append(c)
            obs_by_pair = {(a, b): data.pair_observed(team_hist, a, b) for a, b in itertools.combinations(nodes, 2)}
            adj, edge = _relations(obs_by_pair, len(nodes), index)

            targets = data.target_pairs(team, m, MIN_TARGET_SHARED)
            targets = targets[targets["u"].isin(index) & targets["v"].isin(index)]
            if len(targets) < 5:
                continue
            extras = []
            pf = []
            for t in targets.itertuples():
                obs = obs_by_pair[(t.u, t.v)]
                e = _explainable_and_baselines(data, prof, pool_stats, team_hist, t.u, t.v, obs, reference)
                e.update({"player_u": data.names[t.u], "player_v": data.names[t.v]})
                extras.append(e)
                pf.append([t.shared / mm, float(obs["shared_minutes"] > 0), np.log1p(obs["matches_together"]) / 3])
            extra = pd.DataFrame(extras)
            samples.append(Sample(
                team=team, match_id=m, date=data.match_date[m], split=split_of[m],
                node_ids=nodes, coarse=coarse,
                x_raw=np.array([[r[f] for f in NODE_FEATURES] for r in rows], dtype=np.float64),
                adj=adj,
                pairs=np.array([[index[u], index[v]] for u, v in zip(targets["u"], targets["v"])], dtype=np.int64),
                edge_feat=np.stack([edge[(u, v)] for u, v in zip(targets["u"], targets["v"])]),
                pair_feat=np.array(pf, dtype=np.float32),
                attack_rate=targets["attack_rate"].to_numpy(np.float32),
                defence_rate=targets["defence_rate"].to_numpy(np.float32),
                observed=(extra["hist_shared_minutes"] >= MIN_OBSERVED_SHARED).to_numpy(),
                extra=extra,
            ))
    return samples


# ---------------------------------------------------------------------------
# Scaling
# ---------------------------------------------------------------------------

class Scaler:
    def fit(self, samples):
        x = np.vstack([s.x_raw for s in samples])
        coarse = sum((s.coarse for s in samples), [])
        df = pd.DataFrame(x, columns=NODE_FEATURES)
        df["_c"] = coarse
        self.medians = df[df["profile_missing"] == 0].groupby("_c")[NODE_STATS].median()
        self.global_median = df[df["profile_missing"] == 0][NODE_STATS].median()
        filled = np.vstack([self._impute(s.x_raw, s.coarse) for s in samples])
        self.mean, self.std = filled.mean(0), filled.std(0)
        self.std[self.std < 1e-8] = 1
        return self

    def _impute(self, x, coarse):
        x = x.copy()
        for i, c in enumerate(coarse):
            for k, f in enumerate(NODE_STATS):
                if np.isnan(x[i, k]):
                    med = self.medians.loc[c, f] if c in self.medians.index else np.nan
                    x[i, k] = med if not np.isnan(med) else self.global_median[f]
        return x

    def transform(self, s):
        return ((self._impute(s.x_raw, s.coarse) - self.mean) / self.std).astype(np.float32)

    def to_dict(self):
        return {"mean": self.mean.tolist(), "std": self.std.tolist(),
                "medians": self.medians.to_dict(orient="index"),
                "global_median": self.global_median.to_dict(), "features": NODE_FEATURES}


def tensors(s, x):
    return (torch.as_tensor(x), torch.as_tensor(s.adj), torch.as_tensor(s.pairs),
            torch.as_tensor(s.edge_feat), torch.as_tensor(s.pair_feat))


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def labels(s, thr):
    return np.stack([(s.attack_rate >= thr["attack"]), (s.defence_rate >= thr["defence"])], 1).astype(np.float32)


def predict(model, samples, xs):
    model.eval()
    out = []
    with torch.no_grad():
        for s, x in zip(samples, xs):
            logits, _ = model(*tensors(s, x))
            out.append(torch.sigmoid(logits).numpy())
    return np.vstack(out)


def train_one(train, train_x, val, val_x, thr, seed, use_graph=True, epochs=300, patience=40):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    model = RGCNCompatibility(len(NODE_FEATURES), N_RELATIONS, len(EDGE_FEATURES), len(PAIR_FEATURES),
                              use_graph=use_graph)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3, weight_decay=1e-3)
    loss_fn = nn.BCEWithLogitsLoss()
    train_y = [torch.as_tensor(labels(s, thr)) for s in train]
    val_y = np.vstack([labels(s, thr) for s in val])
    best = {"score": -1, "epoch": 0, "state": None}
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for i in rng.permutation(len(train)):
            logits, _ = model(*tensors(train[i], train_x[i]))
            loss = loss_fn(logits, train_y[i])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        p = predict(model, val, val_x)
        eps = 1e-6
        val_loss = float(-np.mean(val_y * np.log(p + eps) + (1 - val_y) * np.log(1 - p + eps)))
        aucs = [roc_auc_score(val_y[:, k], p[:, k]) for k in range(2)]
        score = float(np.mean(aucs))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_loss": val_loss,
                        "val_auc_attack": aucs[0], "val_auc_defence": aucs[1]})
        if score > best["score"] + 1e-4:
            best = {"score": score, "epoch": epoch, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break
    model.load_state_dict(best["state"])
    return model, pd.DataFrame(history), best


def tabular(samples, xs):
    rows = []
    for s, x in zip(samples, xs):
        xu, xv = x[s.pairs[:, 0]], x[s.pairs[:, 1]]
        rows.append(np.hstack([np.abs(xu - xv), xu + xv, s.edge_feat, s.pair_feat]))
    return np.vstack(rows)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(df, score_cols, thr):
    out = {}
    for target, rate_col in [("attack", "attack_rate"), ("defence", "defence_rate")]:
        y = (df[rate_col] >= thr[target]).astype(int)
        out[target] = {}
        for col in score_cols:
            if col not in df or df[col].isna().all():
                continue
            available = df[col].notna().to_numpy()
            s = df[col]
            res = {}
            for subset, mask in [("all", available), ("observed", df["observed"].to_numpy() & available),
                                 ("hypothetical", ~df["observed"].to_numpy() & available)]:
                if mask.sum() < 20 or y[mask].nunique() < 2 or s[mask].nunique() < 2:
                    continue
                res[subset] = {
                    "spearman": float(spearmanr(s[mask], df.loc[mask, rate_col]).statistic),
                    "roc_auc": float(roc_auc_score(y[mask], s[mask])),
                    "average_precision": float(average_precision_score(y[mask], s[mask])),
                    "n_pairs": int(mask.sum()),
                    "positive_rate": float(y[mask].mean()),
                }
            out[target][col] = res
    return out


def run(n_seeds=5, epochs=300, patience=40):
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    data = InteractionData()
    samples = build_samples(data)
    split = {k: [s for s in samples if s.split == k] for k in ("train", "val", "test")}
    for k, v in split.items():
        print(f"{k:<5}: {len(v)} target graphs, {sum(len(s.pairs) for s in v)} pairs, "
              f"observed-history share {np.mean(np.concatenate([s.observed for s in v])):.2f}")

    thr = {"attack": float(np.median(np.concatenate([s.attack_rate for s in split["train"]]))),
           "defence": float(np.median(np.concatenate([s.defence_rate for s in split["train"]])))}
    print(f"Label thresholds (training medians): attack xG-chain/90 >= {thr['attack']:.3f}, "
          f"defence regains/90 >= {thr['defence']:.3f}")

    scaler = Scaler().fit(split["train"])
    xs = {k: [scaler.transform(s) for s in v] for k, v in split.items()}

    # ---- neural models ----
    preds, histories, models, seed_metrics = {}, [], [], {}
    for name, use_graph in [("rgcn", True), ("mlp_no_message_passing", False)]:
        ps = []
        seed_metrics[name] = []
        for i in range(n_seeds):
            model, hist, best = train_one(split["train"], xs["train"], split["val"], xs["val"], thr,
                                          SEED + i, use_graph, epochs, patience)
            p = predict(model, split["test"], xs["test"])
            ps.append(p)
            hist["model"], hist["seed"] = name, SEED + i
            histories.append(hist)
            if use_graph:
                models.append(model)
            test_df = pd.concat([s.extra.assign(attack_rate=s.attack_rate, defence_rate=s.defence_rate,
                                                observed=s.observed) for s in split["test"]], ignore_index=True)
            seed_metrics[name].append({
                "seed": SEED + i, "best_epoch": best["epoch"], "val_mean_auc": best["score"],
                "test_auc_attack": float(roc_auc_score(test_df["attack_rate"] >= thr["attack"], p[:, 0])),
                "test_auc_defence": float(roc_auc_score(test_df["defence_rate"] >= thr["defence"], p[:, 1])),
            })
            print(f"  {name:<24} seed {SEED + i}: val AUC {best['score']:.3f} @ {best['epoch']} | "
                  f"test AUC attack {seed_metrics[name][-1]['test_auc_attack']:.3f} "
                  f"defence {seed_metrics[name][-1]['test_auc_defence']:.3f}")
        preds[name] = np.mean(ps, axis=0)

    # ---- tabular logistic regression with the same inputs ----
    xt_train, xt_test = tabular(split["train"], xs["train"]), tabular(split["test"], xs["test"])
    y_train = np.vstack([labels(s, thr) for s in split["train"]])
    lr_pred = np.zeros((len(xt_test), 2))
    for k in range(2):
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=3000))
        lr.fit(xt_train, y_train[:, k])
        lr_pred[:, k] = lr.predict_proba(xt_test)[:, 1]

    test_df = pd.concat([s.extra.assign(match_id=s.match_id, team=s.team, date=s.date,
                                        attack_rate=s.attack_rate, defence_rate=s.defence_rate,
                                        observed=s.observed) for s in split["test"]], ignore_index=True)
    for name, p in [("rgcn", preds["rgcn"]), ("mlp_no_message_passing", preds["mlp_no_message_passing"]),
                    ("logreg_tabular", lr_pred)]:
        test_df[f"{name}_attack"] = p[:, 0]
        test_df[f"{name}_defence"] = p[:, 1]

    score_cols_attack = ["pass_frequency", "cosine_similarity", "individual_volume_attack", "pair_history_attack",
                         "explainable_balanced", "explainable_chance_creation",
                         *[f"comp_{c}" for c in COMPONENTS], "logreg_tabular_attack",
                         "mlp_no_message_passing_attack", "rgcn_attack"]
    score_cols_def = ["pass_frequency", "cosine_similarity", "individual_volume_defence", "pair_history_defence",
                      "explainable_balanced", "explainable_defensive_solidity",
                      *[f"comp_{c}" for c in COMPONENTS], "logreg_tabular_defence",
                      "mlp_no_message_passing_defence", "rgcn_defence"]
    ev_a = evaluate(test_df, score_cols_attack, thr)["attack"]
    ev_d = evaluate(test_df, score_cols_def, thr)["defence"]
    results = {"attack": ev_a, "defence": ev_d}

    # ---- save ----
    test_df.to_csv(OUT_DIR / "test_predictions.csv", index=False)
    pd.concat(histories).to_csv(OUT_DIR / "training_history.csv", index=False)
    for i, m in enumerate(models):
        torch.save({"state_dict": m.state_dict(), "config": m.config}, OUT_DIR / f"rgcn_seed{SEED + i}.pt")
    with open(OUT_DIR / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler.to_dict(), f)
    report = {
        "question": "Using only earlier matches, predict which teammate pairs will be jointly involved in "
                    "chance creation (pair xG-chain per 90 shared min) and in open-play regains (per 90).",
        "data": PRIMARY_LABEL + " - both teams of every match",
        "thresholds_training_median": thr,
        "split": {k: {"graphs": len(v), "pairs": int(sum(len(s.pairs) for s in v)),
                      "matches": sorted({int(s.match_id) for s in v})} for k, v in split.items()},
        "node_features": NODE_FEATURES, "edge_features": EDGE_FEATURES, "pair_features": PAIR_FEATURES,
        "relations": [f"{r}_{d}" for r in DIRECTED_RELATIONS for d in ("out", "in")] + JOINT_RELATIONS,
        "seed_metrics": seed_metrics,
        "results": results,
        "objective_weights": OBJECTIVE_WEIGHTS,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print_results(results)

    season_outputs(data, models, scaler)
    save_figures(pd.concat(histories))
    print(f"Saved to {OUT_DIR} ({report['runtime_seconds']} s)")
    return report


def print_results(results):
    for target, res in results.items():
        print(f"\n=== Held-out {target} outcome (test matches) ===")
        print(f"{'method':<38}{'Spearman':>9}{'AUC':>8}{'AP':>8}{'AUC obs':>9}{'AUC hyp':>9}")
        for col, r in res.items():
            a = r.get("all", {})
            o = r.get("observed", {}).get("roc_auc", float("nan"))
            h = r.get("hypothetical", {}).get("roc_auc", float("nan"))
            print(f"{col:<38}{a.get('spearman', float('nan')):>9.3f}{a.get('roc_auc', float('nan')):>8.3f}"
                  f"{a.get('average_precision', float('nan')):>8.3f}{o:>9.3f}{h:>9.3f}")


# ---------------------------------------------------------------------------
# Season-level outputs for the dashboard
# ---------------------------------------------------------------------------

def season_outputs(data, models, scaler, min_minutes=90.0):
    all_matches = data.matches["match_id"].tolist()
    prof = data.profiles(all_matches)
    pool = prof[prof["profile_reliable"]]
    pool_stats = pd.DataFrame({"mean": pool[NODE_STATS[:-len(AXIS_NAMES)]].mean(),
                               "std": pool[NODE_STATS[:-len(AXIS_NAMES)]].std().replace(0, 1)})
    rows, prof_rows = [], []
    for team, team_ms in data.team_matches.items():
        season_min = {p: sum(data.minutes.get((m, p), 0) for m in team_ms)
                      for p in set().union(*[data.match_players[(m, team)] for m in team_ms])}
        players = sorted(p for p, v in season_min.items() if v >= min_minutes)
        if len(players) < 3:
            continue
        reference = ObservedReference([observed_metrics(data.pair_observed(team_ms, a, b))
                                       for a, b in itertools.combinations(players, 2)])
        index = {p: i for i, p in enumerate(players)}
        node_rows, coarse = [], []
        for p in players:
            pos = (data.appearances[(data.appearances["team"] == team) & (data.appearances["player_id"] == p)]
                   .groupby("position")["minutes"].sum().idxmax())
            grp, px, py = POSITION_INFO.get(pos, ("MID", 60, 40))
            r, c = _node_row(prof, p, (grp, px, py), 1.0, True)
            node_rows.append(r)
            coarse.append(c)
            pr = prof.loc[p]
            prof_rows.append({"team": team, "player_id": p, "player": data.names[p], "position": pos,
                              "season_minutes": round(season_min[p], 1),
                              **{a: round(float(pr[a]), 4) for a in AXIS_NAMES},
                              **{f"{s}_p90": round(float(pr[f"{s}_p90"]), 4) for s in PER90_STATS},
                              "pass_completion": round(float(pr["pass_completion"]), 2) if not np.isnan(pr["pass_completion"]) else None,
                              "avg_x": round(float(pr["avg_x"]), 2), "avg_y": round(float(pr["avg_y"]), 2)})
        obs_by_pair = {(a, b): data.pair_observed(team_ms, a, b) for a, b in itertools.combinations(players, 2)}
        adj, edge = _relations(obs_by_pair, len(players), index)
        pairs = list(itertools.combinations(players, 2))
        s = Sample(team=team, match_id=-1, date="season", split="season", node_ids=players, coarse=coarse,
                   x_raw=np.array([[r[f] for f in NODE_FEATURES] for r in node_rows]), adj=adj,
                   pairs=np.array([[index[a], index[b]] for a, b in pairs], dtype=np.int64),
                   edge_feat=np.stack([edge[p] for p in pairs]),
                   pair_feat=np.array([[1.0, float(obs_by_pair[p]["shared_minutes"] > 0),
                                        np.log1p(obs_by_pair[p]["matches_together"]) / 3] for p in pairs], dtype=np.float32),
                   attack_rate=np.zeros(len(pairs)), defence_rate=np.zeros(len(pairs)), observed=np.zeros(len(pairs), bool))
        x = scaler.transform(s)
        rg = np.mean([predict(m, [s], [x]) for m in models], axis=0) if models else np.full((len(pairs), 2), np.nan)
        for k, (a, b) in enumerate(pairs):
            pa, pb = prof.loc[a], prof.loc[b]
            om = observed_metrics(obs_by_pair[(a, b)])
            comps, details = pair_components(pa, pb, om, reference)
            observed = bool(om and om["shared_minutes"] >= MIN_OBSERVED_SHARED)
            zu = ((pa[pool_stats.index].astype(float) - pool_stats["mean"]) / pool_stats["std"]).fillna(0).to_numpy()
            zv = ((pb[pool_stats.index].astype(float) - pool_stats["mean"]) / pool_stats["std"]).fillna(0).to_numpy()
            row = {"team": team, "player_u_id": a, "player_v_id": b,
                   "player_u": data.names[a], "player_v": data.names[b],
                   "status": "observed" if observed else "hypothetical",
                   "shared_minutes": round(om["shared_minutes"], 1) if om else 0.0,
                   "matches_together": om["matches_together"] if om else 0,
                   **{f"obs_{k2}": (round(v2, 4) if observed else None) for k2, v2 in (om or {}).items()
                      if k2 not in ("shared_minutes", "matches_together")},
                   **{f"comp_{c}": (None if v2 is None else round(v2, 4)) for c, v2 in comps.items()},
                   **{f"score_{obj}": round(combine(comps, obj), 4) for obj in OBJECTIVE_WEIGHTS},
                   "supply_direction": "u->v" if details["fit_uv"] >= details["fit_vu"] else "v->u",
                   "redundancy": round(details["redundancy"], 4),
                   "zone_distance": round(details["zone_distance"], 2),
                   "evidence_reliability": round(details["reliability"], 4),
                   "profile_similarity": round(float(zu @ zv / (np.linalg.norm(zu) * np.linalg.norm(zv) + 1e-9)), 4),
                   "rgcn_attack_prob": round(float(rg[k, 0]), 4),
                   "rgcn_defence_prob": round(float(rg[k, 1]), 4)}
            rows.append(row)
    pd.DataFrame(rows).to_csv(OUT_DIR / "season_compatibility.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(OUT_DIR / "season_role_profiles.csv", index=False)
    print(f"Season compatibility rows: {len(rows)}")


def save_figures(history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (model, seed), h in history.groupby(["model", "seed"]):
        style = "-" if model == "rgcn" else "--"
        axes[0].plot(h["epoch"], h["train_loss"], style, color="tab:blue", alpha=0.4)
        axes[0].plot(h["epoch"], h["val_loss"], style, color="tab:orange", alpha=0.4)
        axes[1].plot(h["epoch"], (h["val_auc_attack"] + h["val_auc_defence"]) / 2, style,
                     color="tab:green" if model == "rgcn" else "tab:gray", alpha=0.6)
    axes[0].set(title="R-GCN loss (solid) vs no-message-passing (dashed)", xlabel="epoch", ylabel="BCE")
    axes[1].set(title="Validation mean AUC (attack, defence)", xlabel="epoch")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "role_compat_training.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    args = parser.parse_args()
    run(args.seeds, args.epochs, args.patience)
