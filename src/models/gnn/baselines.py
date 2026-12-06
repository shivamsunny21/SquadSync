"""
Non-neural baselines for the link-prediction experiment. Every baseline is
scored on exactly the same held-out pairs and sees exactly the same
message-passing edges as the GCN.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _neighbour_sets(n_nodes, mp_pairs, mp_weights):
    nbrs = [set() for _ in range(n_nodes)]
    strength = np.zeros(n_nodes)
    for (u, v), w in zip(mp_pairs, mp_weights):
        if w > 0:
            nbrs[u].add(v)
            nbrs[v].add(u)
            strength[u] += w
            strength[v] += w
    return nbrs, strength


def topology_scores(n_nodes, mp_pairs, mp_weights, eval_pairs):
    """Common neighbours, Adamic-Adar, preferential attachment (strength)."""
    nbrs, strength = _neighbour_sets(n_nodes, mp_pairs, mp_weights)
    cn, aa, pa = [], [], []
    for u, v in eval_pairs:
        common = nbrs[u] & nbrs[v]
        cn.append(len(common))
        aa.append(sum(1.0 / np.log(len(nbrs[z])) for z in common if len(nbrs[z]) > 1))
        pa.append(strength[u] * strength[v])
    return np.array(cn, float), np.array(aa, float), np.array(pa, float)


def cosine_scores(x_scaled, eval_pairs):
    x = x_scaled / (np.linalg.norm(x_scaled, axis=1, keepdims=True) + 1e-9)
    return np.array([float(x[u] @ x[v]) for u, v in eval_pairs])


def pair_design_matrix(x_scaled, eval_pairs, pair_feat, topo):
    xu, xv = x_scaled[eval_pairs[:, 0]], x_scaled[eval_pairs[:, 1]]
    cn, aa, pa = topo
    return np.hstack([np.abs(xu - xv), xu * xv, pair_feat,
                      cn[:, None], aa[:, None], np.log1p(pa)[:, None]])


def make_logreg():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=0.5))
