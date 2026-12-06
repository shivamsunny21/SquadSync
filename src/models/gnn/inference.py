"""
Season-level inference for the GCN passing-link model (Module 1a baseline).

    python -m src.models.gnn.inference [--threshold 3]

For every team, builds the 'average match' passing graph (graph_data.build_season_graph),
runs the 5 trained seed models and stores:
  artifacts/gnn/t{k}/season_pair_scores.csv  P(strong passing link) per teammate pair
  artifacts/gnn/t{k}/season_embeddings.csv   32-d player embeddings + 2-D PCA

Interpretation: probability that the pair forms a strong passing link
(>= k completed passes) in a full match together. It is a PASSING-LINK
proxy, not a measure of football compatibility (see src/models/compatibility).
"""

import argparse
import json

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA

from src.config import GNN_DIR, SEED
from src.models.gnn.gcn import GCNLinkPredictor, VARIANTS, normalized_adjacency, structural_node_features
from src.models.gnn.graph_data import NodeFeatureScaler, build_season_graph, load_inputs


def load_models(tag):
    out_dir = GNN_DIR / tag
    paths = sorted(out_dir.glob("gcn_seed*.pt"))
    if not paths:
        raise FileNotFoundError(f"No trained models in {out_dir}; run src.models.gnn.train_compatibility first.")
    models, variant = [], None
    for p in paths:
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        m = GCNLinkPredictor(**ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        models.append(m)
        variant = ckpt.get("variant", "gcn_plain")
    with open(out_dir / "scaler.json", "r", encoding="utf-8") as f:
        scaler = NodeFeatureScaler.from_dict(json.load(f))
    return models, variant, scaler


def season_scores(team, models, variant, scaler, appearances, passes, player_match):
    g = build_season_graph(team, appearances, passes, player_match)
    x = scaler.transform(g)
    mp = np.where(g.pair_weight > 0)[0]
    _, use_struct, _ = VARIANTS[variant]
    if use_struct:
        x = np.hstack([x, structural_node_features(g.n_nodes, g.pairs[mp], g.pair_weight[mp])])
    a_hat = normalized_adjacency(g.n_nodes, g.pairs[mp], g.pair_weight[mp])
    xt = torch.as_tensor(x, dtype=torch.float32)
    probs, embs = [], []
    with torch.no_grad():
        for m in models:
            logits, h = m(xt, a_hat, torch.as_tensor(g.pairs), torch.as_tensor(g.pair_feat))
            probs.append(torch.sigmoid(logits).numpy())
            embs.append(h.numpy())
    return g, np.mean(probs, axis=0), np.mean(embs, axis=0)


def run(threshold=3):
    tag = f"t{threshold}"
    models, variant, scaler = load_models(tag)
    appearances, passes, matches, player_match = load_inputs()
    pair_rows, emb_rows = [], []
    for team in sorted(appearances["team"].unique()):
        g, prob, emb = season_scores(team, models, variant, scaler, appearances, passes, player_match)
        if g.n_nodes < 3:
            continue
        for k, (i, j) in enumerate(g.pairs):
            pair_rows.append({
                "team": team, "player_u_id": g.node_ids[i], "player_v_id": g.node_ids[j],
                "player_u": g.node_names[i], "player_v": g.node_names[j],
                "gcn_strong_link_prob": round(float(prob[k]), 4),
                "passes_per_match_together": round(float(g.pair_weight[k]), 2),
                "matches_together": int(g.meta["matches_together"][k]),
                "status": "observed" if g.meta["matches_together"][k] > 0 else "never played together",
            })
        coords = PCA(n_components=2, random_state=SEED).fit_transform(emb) if g.n_nodes >= 3 else np.zeros((g.n_nodes, 2))
        for i in range(g.n_nodes):
            emb_rows.append({"team": team, "player_id": g.node_ids[i], "player": g.node_names[i],
                             "position": g.node_positions[i], "group": g.meta["coarse"][i],
                             "season_minutes": round(g.meta["season_minutes"][i], 1),
                             "pca_x": float(coords[i, 0]), "pca_y": float(coords[i, 1]),
                             **{f"emb_{d}": float(emb[i, d]) for d in range(emb.shape[1])}})
    out_dir = GNN_DIR / tag
    pd.DataFrame(pair_rows).to_csv(out_dir / "season_pair_scores.csv", index=False)
    pd.DataFrame(emb_rows).to_csv(out_dir / "season_embeddings.csv", index=False)
    print(f"Saved {len(pair_rows)} pair scores and {len(emb_rows)} embeddings to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=int, default=3)
    run(parser.parse_args().threshold)
