"""
Train and evaluate the GCN player-compatibility (strong passing link) model.

    python -m src.models.gnn.train_compatibility                # threshold 3 (primary)
    python -m src.models.gnn.train_compatibility --threshold 1  # any completed pass

Protocol (leakage controls in CAPS):
  1. Matches are split CHRONOLOGICALLY in the proportions 22 : 6 : 6
     (src/models/splits.py; exactly 22 / 6 / 6 for the 34-match default
     dataset, ~246 / 67 / 67 for a 380-match league season; a match date is
     never split). Each match yields two graphs (both teams).
  2. Node profiles use TRAINING MATCHES ONLY (leave-one-match-out for
     training graphs).
  3. Training: every step, each training graph's candidate pairs are randomly
     split 80/20. Edges of the 80% form the message-passing graph; the loss is
     computed ONLY on the other 20% (supervision pairs are never in A_hat).
  4. Validation / test: 5-fold pair cross-fitting inside every unseen graph.
     Each held-out fold is REMOVED FROM MESSAGE PASSING and predicted from the
     remaining folds, so every pair is scored exactly once.
  5. Baselines see identical folds and identical message-passing edges.
  6. Architecture variant (plain / residual / + structural features) is
     SELECTED ON VALIDATION AUC ONLY; the test set is touched once.
  7. Results are averaged over 5 random seeds (init + sampling).
"""

import argparse
import json
import time

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from torch import nn

from src.config import FIGURES_DIR, GNN_DIR, PRIMARY_LABEL, SEED, ensure_dirs
from src.models.gnn import baselines as bl
from src.models.splits import chronological_match_split
from src.models.gnn.gcn import (
    VARIANTS,
    GCNLinkPredictor,
    normalized_adjacency,
    pair_topology_features,
    set_seed,
    structural_node_features,
)
from src.models.gnn.graph_data import (
    NODE_FEATURES,
    NodeFeatureScaler,
    ProfileProvider,
    build_team_match_graphs,
    load_inputs,
)

N_FOLDS = 5
SUP_FRACTION = 0.2


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def prepare_inputs(g, x_scaled, mp_idx, target_idx, variant):
    """Model inputs for one graph given message-passing pairs and target pairs."""
    _, use_struct, use_ptopo = VARIANTS[variant]
    mp = mp_idx[g.pair_weight[mp_idx] > 0]
    mp_pairs, mp_w = g.pairs[mp], g.pair_weight[mp]
    a_hat = normalized_adjacency(g.n_nodes, mp_pairs, mp_w)
    x = x_scaled
    if use_struct:
        x = np.hstack([x, structural_node_features(g.n_nodes, mp_pairs, mp_w)])
    pf = g.pair_feat[target_idx]
    if use_ptopo:
        pf = np.hstack([pf, pair_topology_features(g.n_nodes, mp_pairs, mp_w, g.pairs[target_idx])])
    return (torch.as_tensor(x, dtype=torch.float32), a_hat,
            torch.as_tensor(g.pairs[target_idx]), torch.as_tensor(pf, dtype=torch.float32),
            mp_pairs, mp_w)


def input_dims(variant):
    _, use_struct, use_ptopo = VARIANTS[variant]
    return len(NODE_FEATURES) + (2 if use_struct else 0), 1 + (2 if use_ptopo else 0)


def make_fold_assignment(graphs, seed=SEED):
    """Fixed pair folds for val/test graphs (identical for every model & seed)."""
    rng = np.random.default_rng(seed)
    return [rng.permutation(len(g.pairs)) % N_FOLDS for g in graphs]


def make_eval_items(graphs, x_scaled, folds, threshold, variant):
    items = []
    for gi, g in enumerate(graphs):
        y = g.labels(threshold)
        for k in range(N_FOLDS):
            ev = np.where(folds[gi] == k)[0]
            mp = np.where(folds[gi] != k)[0]
            x, a_hat, pairs, pf, mp_pairs, mp_w = prepare_inputs(g, x_scaled[gi], mp, ev, variant)
            items.append({"graph": gi, "fold": k, "eval_idx": ev, "mp_pairs": mp_pairs,
                          "mp_weights": mp_w, "a_hat": a_hat, "x": x, "eval_pairs": pairs,
                          "eval_pair_feat": pf, "y": y[ev], "w": g.pair_weight[ev]})
    return items


def metrics(y, score, prob=None):
    out = {
        "roc_auc": float(roc_auc_score(y, score)),
        "average_precision": float(average_precision_score(y, score)),
        "spearman_vs_passes": None,
        "n_pairs": int(len(y)),
        "positive_rate": float(np.mean(y)),
    }
    if prob is not None:
        p = np.clip(prob, 1e-6, 1 - 1e-6)
        out["log_loss"] = float(log_loss(y, p, labels=[0, 1]))
        out["brier"] = float(brier_score_loss(y, p))
    return out


def predict_items(model, items):
    model.eval()
    scores = []
    with torch.no_grad():
        for it in items:
            logits, _ = model(it["x"], it["a_hat"], it["eval_pairs"], it["eval_pair_feat"])
            scores.append(logits.numpy())
    return scores


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one(train_graphs, train_x, val_items, threshold, seed, variant, use_graph=True,
              epochs=300, patience=40, lr=5e-3, weight_decay=5e-4):
    set_seed(seed)
    rng = np.random.default_rng(seed)
    in_dim, n_pair = input_dims(variant)
    model = GCNLinkPredictor(in_dim, n_pair_feats=n_pair, use_graph=use_graph,
                             residual=VARIANTS[variant][0])
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    loss_fn = nn.BCEWithLogitsLoss()

    labels = [torch.as_tensor(g.labels(threshold)) for g in train_graphs]
    val_y = np.concatenate([it["y"] for it in val_items])

    history, best = [], {"auc": -1, "epoch": -1, "state": None}
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for gi in rng.permutation(len(train_graphs)):
            g = train_graphs[gi]
            perm = rng.permutation(len(g.pairs))
            n_sup = max(1, int(SUP_FRACTION * len(perm)))
            sup, mp = perm[:n_sup], perm[n_sup:]
            x, a_hat, pairs, pfeat, _, _ = prepare_inputs(g, train_x[gi], mp, sup, variant)
            logits, _ = model(x, a_hat, pairs, pfeat)
            loss = loss_fn(logits, labels[gi][sup])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())

        val_logits = np.concatenate(predict_items(model, val_items))
        val_prob = 1 / (1 + np.exp(-val_logits))
        val_loss = float(log_loss(val_y, np.clip(val_prob, 1e-6, 1 - 1e-6), labels=[0, 1]))
        val_auc = float(roc_auc_score(val_y, val_logits))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "val_loss": val_loss, "val_auc": val_auc})
        if val_auc > best["auc"] + 1e-4:
            best = {"auc": val_auc, "epoch": epoch,
                    "state": {k: v.clone() for k, v in model.state_dict().items()}}
        elif epoch - best["epoch"] >= patience:
            break

    model.load_state_dict(best["state"])
    return model, pd.DataFrame(history), best


# ---------------------------------------------------------------------------
# Baselines on identical folds
# ---------------------------------------------------------------------------

def baseline_scores(items, x_scaled_by_graph, graphs, lr_model, history_lookup):
    out = {k: [] for k in ["feature_cosine", "common_neighbours", "adamic_adar",
                           "pref_attachment", "logreg_pair_topology", "historical_pair_rate"]}
    for it in items:
        g = graphs[it["graph"]]
        x = x_scaled_by_graph[it["graph"]]
        ev_pairs = g.pairs[it["eval_idx"]]
        topo = bl.topology_scores(g.n_nodes, it["mp_pairs"], it["mp_weights"], ev_pairs)
        out["feature_cosine"].append(bl.cosine_scores(x, ev_pairs))
        out["common_neighbours"].append(topo[0])
        out["adamic_adar"].append(topo[1])
        out["pref_attachment"].append(topo[2])
        design = bl.pair_design_matrix(x, ev_pairs, g.pair_feat[it["eval_idx"]], topo)
        out["logreg_pair_topology"].append(lr_model.predict_proba(design)[:, 1])
        hist = []
        for u, v in ev_pairs:
            key = (g.team, g.node_ids[u], g.node_ids[v])
            hist.append(history_lookup.get(key, -1.0))
        out["historical_pair_rate"].append(np.array(hist))
    return {k: np.concatenate(v) for k, v in out.items()}


def fit_logreg(train_graphs, train_x, threshold, seed, n_splits=5):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for g, x in zip(train_graphs, train_x):
        y = g.labels(threshold)
        for _ in range(n_splits):
            perm = rng.permutation(len(g.pairs))
            n_sup = max(1, int(SUP_FRACTION * len(perm)))
            sup, mp = perm[:n_sup], perm[n_sup:]
            mp = mp[g.pair_weight[mp] > 0]
            topo = bl.topology_scores(g.n_nodes, g.pairs[mp], g.pair_weight[mp], g.pairs[sup])
            xs.append(bl.pair_design_matrix(x, g.pairs[sup], g.pair_feat[sup], topo))
            ys.append(y[sup])
    model = bl.make_logreg()
    model.fit(np.vstack(xs), np.concatenate(ys))
    return model


def build_history_lookup(train_graphs):
    """Mean completed passes per match together, using TRAINING matches only."""
    acc = {}
    for g in train_graphs:
        for (u, v), w in zip(g.pairs, g.pair_weight):
            key = (g.team, g.node_ids[u], g.node_ids[v])
            acc.setdefault(key, []).append(float(w))
    return {k: float(np.mean(v)) for k, v in acc.items()}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(threshold=3, n_seeds=5, epochs=300, patience=40, variant=None):
    ensure_dirs()
    t0 = time.time()
    tag = f"t{threshold}"
    appearances, passes, matches, player_match = load_inputs()
    train_ids, val_ids, test_ids = chronological_match_split(matches)

    provider = ProfileProvider(player_match, train_ids)
    graphs = build_team_match_graphs(provider, appearances, passes, matches)
    split = {"train": [g for g in graphs if g.match_id in train_ids],
             "val": [g for g in graphs if g.match_id in val_ids],
             "test": [g for g in graphs if g.match_id in test_ids]}
    assert not set(train_ids) & (set(val_ids) | set(test_ids)), "match leakage between splits"

    scaler = NodeFeatureScaler().fit(split["train"])
    xs = {k: [scaler.transform(g) for g in v] for k, v in split.items()}
    val_folds = make_fold_assignment(split["val"])
    test_folds = make_fold_assignment(split["test"], seed=SEED + 1)

    print(f"Graphs: train {len(split['train'])}, val {len(split['val'])}, test {len(split['test'])}")

    # ---- 1) architecture selection on VALIDATION ONLY ----
    selection = {}
    if variant is None:
        for name in VARIANTS:
            v_items = make_eval_items(split["val"], xs["val"], val_folds, threshold, name)
            aucs = []
            for s_ in range(2):
                _, _, best = train_one(split["train"], xs["train"], v_items, threshold, SEED + 100 + s_,
                                       name, epochs=epochs, patience=patience)
                aucs.append(best["auc"])
            selection[name] = float(np.mean(aucs))
            print(f"  [selection] {name:<26} mean val AUC {selection[name]:.4f}")
        variant = max(selection, key=selection.get)
    print(f"Selected variant: {variant}")

    val_items = make_eval_items(split["val"], xs["val"], val_folds, threshold, variant)
    test_items = make_eval_items(split["test"], xs["test"], test_folds, threshold, variant)
    test_y = np.concatenate([it["y"] for it in test_items])
    test_w = np.concatenate([it["w"] for it in test_items])
    print(f"Pairs: train {sum(len(g.pairs) for g in split['train'])}, "
          f"val {sum(len(it['y']) for it in val_items)}, test {len(test_y)}; "
          f"test positive rate {test_y.mean():.3f} (threshold >= {threshold} passes)")

    results = {}
    histories = []
    gcn_test_scores, mlp_test_scores = [], []
    gcn_models = []

    # ---- 2) final evaluation: selected GCN vs identical model without message passing ----
    for model_name, use_graph in [("gcn", True), ("mlp_no_message_passing", False)]:
        per_seed = []
        for s_ in range(n_seeds):
            seed = SEED + s_
            model, hist, best = train_one(split["train"], xs["train"], val_items, threshold, seed,
                                          variant, use_graph=use_graph, epochs=epochs, patience=patience)
            logits = np.concatenate(predict_items(model, test_items))
            prob = 1 / (1 + np.exp(-logits))
            m = metrics(test_y, logits, prob)
            m["spearman_vs_passes"] = float(spearmanr(logits, test_w).statistic)
            m["best_epoch"], m["val_auc"] = best["epoch"], best["auc"]
            per_seed.append(m)
            hist["model"], hist["seed"] = model_name, seed
            histories.append(hist)
            (gcn_test_scores if use_graph else mlp_test_scores).append(prob)
            if use_graph:
                gcn_models.append(model)
            print(f"  {model_name:<24} seed {seed}: test AUC {m['roc_auc']:.3f}  AP {m['average_precision']:.3f}  "
                  f"val AUC {best['auc']:.3f} @ epoch {best['epoch']}")
        results[model_name] = summarise(per_seed)

    # ---- baselines (deterministic, except logreg sampling seed) ----
    lr_model = fit_logreg(split["train"], xs["train"], threshold, SEED)
    hist_lookup = build_history_lookup(split["train"])
    bscores = baseline_scores(test_items, xs["test"], split["test"], lr_model, hist_lookup)
    for name, score in bscores.items():
        prob = score if name == "logreg_pair_topology" else None
        m = metrics(test_y, score, prob)
        m["spearman_vs_passes"] = float(spearmanr(score, test_w).statistic)
        results[name] = {k: {"mean": v, "std": 0.0} if isinstance(v, float) else v for k, v in m.items()}
    results["historical_pair_rate"]["coverage"] = float(np.mean(bscores["historical_pair_rate"] >= 0))
    results["gcn_ensemble"] = {k: {"mean": v, "std": 0.0} if isinstance(v, float) else v for k, v in
                               metrics(test_y, np.mean(gcn_test_scores, axis=0), np.mean(gcn_test_scores, axis=0)).items()}
    results["gcn_ensemble"]["spearman_vs_passes"] = {"mean": float(spearmanr(np.mean(gcn_test_scores, axis=0), test_w).statistic), "std": 0.0}

    # ---- save artifacts ----
    out_dir = GNN_DIR / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    for i, model in enumerate(gcn_models):
        torch.save({"state_dict": model.state_dict(), "config": model.config, "variant": variant,
                    "threshold": threshold}, out_dir / f"gcn_seed{SEED + i}.pt")
    with open(out_dir / "scaler.json", "w", encoding="utf-8") as f:
        json.dump(scaler.to_dict(), f)
    pd.concat(histories).to_csv(out_dir / "training_history.csv", index=False)

    # test predictions (for ROC/PR curves & inspection)
    rows = []
    for it in test_items:
        g = split["test"][it["graph"]]
        for (u, v), w, y in zip(g.pairs[it["eval_idx"]], it["w"], it["y"]):
            rows.append({"match_id": g.match_id, "team": g.team, "match_date": g.match_date,
                         "player_u": g.node_names[u], "player_v": g.node_names[v],
                         "passes": int(w), "label": int(y)})
    pred = pd.DataFrame(rows)
    pred["gcn"] = np.mean(gcn_test_scores, axis=0)
    pred["mlp_no_message_passing"] = np.mean(mlp_test_scores, axis=0)
    for name, score in bscores.items():
        pred[name] = score
    pred.to_csv(out_dir / "test_predictions.csv", index=False)

    report = {
        "task": f"strong passing link: >= {threshold} completed passes between two teammates in a match",
        "threshold": threshold,
        "data": PRIMARY_LABEL + " - both teams of every match",
        "split": {"train_matches": train_ids, "val_matches": val_ids, "test_matches": test_ids,
                  "train_graphs": len(split["train"]), "val_graphs": len(split["val"]),
                  "test_graphs": len(split["test"]),
                  "train_pairs": int(sum(len(g.pairs) for g in split["train"])),
                  "test_pairs": int(len(test_y)), "test_positive_rate": float(test_y.mean())},
        "node_features": NODE_FEATURES,
        "variant": variant,
        "variant_selection_val_auc": selection,
        "seeds": [SEED + s for s in range(n_seeds)],
        "results": results,
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(out_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    save_figures(pd.concat(histories), pred, tag)
    print_table(results)
    print(f"Artifacts saved to {out_dir}  ({report['runtime_seconds']} s)")
    return report


def summarise(per_seed):
    keys = [k for k, v in per_seed[0].items() if isinstance(v, (int, float)) and v is not None]
    out = {}
    for k in keys:
        vals = [m[k] for m in per_seed]
        out[k] = {"mean": float(np.mean(vals)), "std": float(np.std(vals))}
    out["per_seed"] = per_seed
    return out


def print_table(results):
    print(f"\n{'model':<26}{'ROC-AUC':>16}{'AP':>16}{'Spearman':>12}")
    for name, r in results.items():
        auc, ap, sp = r["roc_auc"], r["average_precision"], r["spearman_vs_passes"]
        print(f"{name:<26}{auc['mean']:>9.3f} ±{auc['std']:.3f}{ap['mean']:>9.3f} ±{ap['std']:.3f}"
              f"{sp['mean']:>12.3f}")


def save_figures(history, pred, tag):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for (model, seed), h in history.groupby(["model", "seed"]):
        style = "-" if model == "gcn" else "--"
        axes[0].plot(h["epoch"], h["train_loss"], style, alpha=0.5, color="tab:blue" if model == "gcn" else "tab:gray")
        axes[0].plot(h["epoch"], h["val_loss"], style, alpha=0.5, color="tab:orange" if model == "gcn" else "tab:brown")
        axes[1].plot(h["epoch"], h["val_auc"], style, alpha=0.6, color="tab:green" if model == "gcn" else "tab:gray")
    axes[0].set(title="Loss (blue/orange = GCN train/val; dashed = MLP ablation)", xlabel="epoch", ylabel="BCE")
    axes[1].set(title="Validation ROC-AUC", xlabel="epoch", ylabel="AUC")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"gnn_{tag}_training.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 5.5))
    for col in ["gcn", "mlp_no_message_passing", "logreg_pair_topology", "historical_pair_rate", "feature_cosine", "adamic_adar"]:
        fpr, tpr, _ = roc_curve(pred["label"], pred[col])
        ax.plot(fpr, tpr, label=f"{col} ({roc_auc_score(pred['label'], pred[col]):.3f})")
    ax.plot([0, 1], [0, 1], "k:", lw=1)
    ax.set(title=f"Test ROC - strong link ({tag})", xlabel="FPR", ylabel="TPR")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / f"gnn_{tag}_roc.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--threshold", type=int, default=3)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=40)
    parser.add_argument("--variant", choices=list(VARIANTS), default=None,
                        help="Skip validation-based selection and use this variant.")
    args = parser.parse_args()
    run(args.threshold, args.seeds, args.epochs, args.patience, args.variant)
