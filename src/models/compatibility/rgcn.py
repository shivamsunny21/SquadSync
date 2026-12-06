"""
Relational Graph Convolutional Network (R-GCN, Schlichtkrull et al. 2018)
with an edge-aware pair decoder, in plain PyTorch.

    h_i' = W_0 h_i + sum_r sum_j  A_r[i, j] * W_r h_j
    A_r  = row-normalised weighted adjacency of relation r
    W_r  = sum_b a_rb V_b        (basis decomposition, regularises the many
                                  relation types on a small dataset)

Relations (directed relations appear twice: outgoing and incoming):
    passes, progressive passes, chance-creating passes (key + through balls),
    final-third receptions, box receptions (each u -> v and v -> u),
    joint xG-chain involvement, joint regains (undirected)
All relation weights come from REFERENCE (historical) matches only.

The decoder is edge-aware: it sees both node embeddings AND the pair's own
historical relation vector, and outputs two logits:
    [high joint chance involvement, high joint regain involvement]
"""

import torch
from torch import nn


class RGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim, n_relations, n_bases=3):
        super().__init__()
        self.bases = nn.Parameter(torch.empty(n_bases, in_dim, out_dim))
        self.coef = nn.Parameter(torch.empty(n_relations, n_bases))
        self.self_loop = nn.Linear(in_dim, out_dim)
        nn.init.xavier_uniform_(self.bases)
        nn.init.xavier_uniform_(self.coef)

    def forward(self, x, adj):
        # adj: [R, N, N]
        w = torch.einsum("rb,bio->rio", self.coef, self.bases)   # [R, in, out]
        neigh = torch.einsum("rij,jk->rik", adj, x)                # [R, N, in]
        msg = torch.einsum("rik,rko->io", neigh, w)                # [N, out]
        return self.self_loop(x) + msg


class RGCNCompatibility(nn.Module):
    def __init__(self, in_dim, n_relations, n_edge_feats, n_pair_feats,
                 hidden=32, emb=32, dropout=0.3, n_bases=3, use_graph=True, n_outputs=2):
        super().__init__()
        self.l1 = RGCNLayer(in_dim, hidden, n_relations, n_bases)
        self.l2 = RGCNLayer(hidden, emb, n_relations, n_bases)
        self.dropout = nn.Dropout(dropout)
        self.use_graph = use_graph
        self.decoder = nn.Sequential(
            nn.Linear(2 * emb + n_edge_feats + n_pair_feats, 32), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(32, n_outputs),
        )
        self.config = dict(in_dim=in_dim, n_relations=n_relations, n_edge_feats=n_edge_feats,
                           n_pair_feats=n_pair_feats, hidden=hidden, emb=emb, dropout=dropout,
                           n_bases=n_bases, use_graph=use_graph, n_outputs=n_outputs)

    def embed(self, x, adj):
        if not self.use_graph:
            adj = torch.zeros_like(adj)  # ablation: no message passing
        h = torch.relu(self.l1(x, adj))
        h = self.dropout(h)
        return self.l2(h, adj)

    def forward(self, x, adj, pairs, edge_feat, pair_feat):
        h = self.embed(x, adj)
        hu, hv = h[pairs[:, 0]], h[pairs[:, 1]]
        z = torch.cat([hu * hv, (hu - hv).abs(), edge_feat, pair_feat], dim=1)
        return self.decoder(z), h
