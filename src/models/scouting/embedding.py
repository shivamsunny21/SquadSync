"""
Player universe: a 2-D map of every style fingerprint (added 2026-12-15).

    python -m src.models.scouting.embedding        # after src.models.scouting.fingerprint (and roles)

t-SNE (cosine distance, perplexity 30, PCA initialisation, fixed seed) of the season fingerprints that the
look-alike search uses (the standardised, group-weighted z_ columns of profiles.parquet). A 2-D picture
cannot keep every distance, so two checks say how far to trust it:
* trustworthiness (scikit-learn, 10 neighbours): 1 = no false neighbours in the map;
* recall@10: of each player's 10 nearest fingerprints in the full space, how many are among his 10 nearest
  points on the map (chance: 10 / (n − 1)).
Only neighbourhoods are meaningful: distances between clusters and the axes of a t-SNE map are not.
Centre-backs and full-backs each form two groups on the map; side_split reports that the groups are
left- and right-sided players (mean touch height across the pitch).

Output: artifacts/cross_league/scouting/player_map.parquet (league_key, player_id, x, y), player_map.json
"""

import json

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE, trustworthiness

from src.config import SEED
from src.models.scouting.fingerprint import OUT_DIR

K = 10


def knn(X, k, metric="cosine"):
    if metric == "cosine":
        U = X / np.clip(np.linalg.norm(X, axis=1, keepdims=True), 1e-12, None)
        D = 1 - U @ U.T
    else:
        D = ((X[:, None, :] - X[None, :, :]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return np.argsort(D, axis=1)[:, :k]


def recall_at_k(X_full, X_map, k=K):
    a, b = knn(X_full, k, "cosine"), knn(X_map, k, "euclidean")
    return float(np.mean([len(set(a[i]) & set(b[i])) / k for i in range(len(a))]))


def side_split(p, Y):
    """Centre-backs and full-backs each form two groups on the map: split each role into two clusters (k-means on
    the map) and report the clusters' mean touch height across the pitch (touch_y; low = left touchline)."""
    role = p["position"].replace({"WB": "FB"}).to_numpy()
    out = {}
    for r in ("CB", "FB"):
        i = np.flatnonzero(role == r)
        lab = KMeans(2, n_init=10, random_state=SEED).fit_predict(Y[i])
        ty = [float(p["touch_y"].to_numpy()[i][lab == k].mean()) for k in (0, 1)]
        order = np.argsort(ty)
        out[r] = {"touch_y": [ty[k] for k in order], "n": [int((lab == k).sum()) for k in order]}
    return out


def main():
    p = pd.read_parquet(OUT_DIR / "profiles.parquet")
    z = [c for c in p.columns if c.startswith("z_")]
    X = p[z].to_numpy(float)
    Y = TSNE(n_components=2, metric="cosine", perplexity=30, init="pca", random_state=SEED,
             max_iter=1500).fit_transform(X)
    tw = float(trustworthiness(X, Y, n_neighbors=K, metric="cosine"))
    rec = recall_at_k(X, Y)
    out = p[["league_key", "player_id"]].assign(x=Y[:, 0].astype("float32"), y=Y[:, 1].astype("float32"))
    out.to_parquet(OUT_DIR / "player_map.parquet", index=False)
    res = {"n_players": int(len(p)), "method": "t-SNE, cosine, perplexity 30, PCA init, 1500 iterations, "
                                               f"seed {SEED}",
           "trustworthiness_k10": tw, "recall_at_10": rec, "recall_chance": K / (len(p) - 1),
           "note": "Only neighbourhoods are meaningful; distances between clusters and the axes are not.",
           "n_features": len(z), "side_split": side_split(p, Y)}
    with open(OUT_DIR / "player_map.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(f"  {len(p)} players: trustworthiness {tw:.3f}, recall@10 {rec:.3f} (chance {res['recall_chance']:.4f})")
    for r, v in res["side_split"].items():
        print(f"  {r}: two map clusters, mean touch y {v['touch_y'][0]:.1f} (n={v['n'][0]}) vs "
              f"{v['touch_y'][1]:.1f} (n={v['n'][1]})")
    print(f"Saved player_map.parquet and player_map.json -> {OUT_DIR}")


if __name__ == "__main__":
    main()
