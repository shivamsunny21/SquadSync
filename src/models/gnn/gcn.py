"""
Two-layer Graph Convolutional Network (Kipf & Welling, 2017) for link
prediction, implemented in plain PyTorch (no PyTorch Geometric needed).

Propagation rule per layer:
    H' = A_hat @ H @ W,     A_hat = D^-1/2 (A + I) D^-1/2
where A holds log(1 + passes) edge weights from the MESSAGE-PASSING edges
only. Held-out pairs are never part of A.

Link head: a symmetric MLP on [h_u * h_v, |h_u - h_v|, pair features]
produces a logit; BCEWithLogitsLoss is used for training.
"""

import numpy as np
import torch
from torch import nn


def normalized_adjacency(n_nodes, pairs, weights, add_self_loops=True):
    """Dense symmetric-normalised adjacency (graphs here have <= 30 nodes)."""
    a = torch.zeros((n_nodes, n_nodes), dtype=torch.float32)
    if len(pairs):
        idx = torch.as_tensor(pairs, dtype=torch.long)
        w = torch.log1p(torch.as_tensor(weights, dtype=torch.float32))
        a[idx[:, 0], idx[:, 1]] = w
        a[idx[:, 1], idx[:, 0]] = w
    if add_self_loops:
        a = a + torch.eye(n_nodes)
    deg = a.sum(dim=1)
    d_inv_sqrt = torch.where(deg > 0, deg.pow(-0.5), torch.zeros_like(deg))
    return d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :]


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, a_hat):
        # message passing: aggregate transformed neighbour features
        return a_hat @ self.linear(x)


class GCNEncoder(nn.Module):
    """
    Two stacked GCN layers. Optional residual skip (z = GCN(x) + W_skip x)
    counteracts over-smoothing on small, dense passing graphs, where plain
    neighbourhood averaging pulls every player towards the team mean.
    """

    def __init__(self, in_dim, hidden_dim=64, emb_dim=32, dropout=0.2, use_graph=True,
                 residual=False):
        super().__init__()
        self.gc1 = GCNLayer(in_dim, hidden_dim)
        self.gc2 = GCNLayer(hidden_dim, emb_dim)
        self.skip = nn.Linear(in_dim, emb_dim, bias=False) if residual else None
        self.dropout = nn.Dropout(dropout)
        self.use_graph = use_graph  # False -> MLP ablation (A_hat = I)

    def forward(self, x, a_hat):
        if not self.use_graph:
            a_hat = torch.eye(x.shape[0])
        h = torch.relu(self.gc1(x, a_hat))
        h = self.dropout(h)
        z = self.gc2(h, a_hat)
        if self.skip is not None:
            z = z + self.skip(x)
        return z


class PairDecoder(nn.Module):
    def __init__(self, emb_dim, n_pair_feats=1, hidden=32, dropout=0.1):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * emb_dim + n_pair_feats, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, h, pairs, pair_feat):
        hu, hv = h[pairs[:, 0]], h[pairs[:, 1]]
        z = torch.cat([hu * hv, (hu - hv).abs(), pair_feat], dim=1)
        return self.mlp(z).squeeze(-1)  # logits


class GCNLinkPredictor(nn.Module):
    def __init__(self, in_dim, hidden_dim=64, emb_dim=32, dropout=0.2,
                 n_pair_feats=1, use_graph=True, residual=False):
        super().__init__()
        self.encoder = GCNEncoder(in_dim, hidden_dim, emb_dim, dropout, use_graph, residual)
        self.decoder = PairDecoder(emb_dim, n_pair_feats)
        self.config = dict(in_dim=in_dim, hidden_dim=hidden_dim, emb_dim=emb_dim,
                           dropout=dropout, n_pair_feats=n_pair_feats, use_graph=use_graph,
                           residual=residual)

    def forward(self, x, a_hat, pairs, pair_feat):
        h = self.encoder(x, a_hat)
        return self.decoder(h, pairs, pair_feat), h


def structural_node_features(n_nodes, mp_pairs, mp_weights):
    """
    Degree features of the MESSAGE-PASSING graph only (never held-out pairs):
    log weighted degree and unweighted degree fraction. Symmetric GCN
    normalisation removes degree magnitude, so it is supplied explicitly.
    """
    strength = np.zeros(n_nodes)
    degree = np.zeros(n_nodes)
    for (u, v), w in zip(mp_pairs, mp_weights):
        if w > 0:
            strength[u] += w
            strength[v] += w
            degree[u] += 1
            degree[v] += 1
    return np.stack([np.log1p(strength) / 4.0, degree / max(1, n_nodes - 1)], axis=1).astype(np.float32)


def pair_topology_features(n_nodes, mp_pairs, mp_weights, eval_pairs):
    """Common-neighbour count (normalised) and Adamic-Adar on the MP graph."""
    nbrs = [set() for _ in range(n_nodes)]
    for (u, v), w in zip(mp_pairs, mp_weights):
        if w > 0:
            nbrs[u].add(v)
            nbrs[v].add(u)
    out = np.zeros((len(eval_pairs), 2), dtype=np.float32)
    for k, (u, v) in enumerate(eval_pairs):
        common = nbrs[u] & nbrs[v]
        out[k, 0] = len(common) / max(1, n_nodes - 2)
        out[k, 1] = sum(1.0 / np.log(len(nbrs[z])) for z in common if len(nbrs[z]) > 1) / 5.0
    return out


VARIANTS = {
    # name: (residual, structural node features, pair topology features)
    "gcn_plain":            (False, False, False),
    "gcn_residual":         (True,  False, False),
    "gcn_residual_struct":  (True,  True,  False),
    "gcn_residual_struct_cn": (True, True, True),
}


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
