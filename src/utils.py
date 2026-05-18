"""
SAGE — Shared utilities

Paper: https://arxiv.org/abs/2605.12061
Authors: Wang et al. (NeurIPS 2026)

Implements: graph pre-processing and topological structural-feature computation
shared by the GFM memory reader (model.py) and the loss/training code.

Section references:
  §Appendix L.1 — normalized structural graph A_s          (Eq. 213)
  §Appendix L.2 — node-level structural features ϕ(v)      (Eq. 214-216)
  §Appendix L.3 — edge-pair structural features ψ(u,v)     (Eq. 217-218)
  §Appendix L.4 — graph-level summary r_G and normalization (Eq. 219-221)
  §Appendix L.6 — GCN message-passing normalization        (Eq. 227)
"""

from __future__ import annotations

from typing import Optional

import torch
import yaml


# ---------------------------------------------------------------------------
# Config loading
# ---------------------------------------------------------------------------

def load_config(config_path: str = "configs/base.yaml") -> dict:
    """Load the YAML config. The single source of truth for all hyperparameters."""
    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# Graph normalization — §Appendix L.1, Eq. 213
# ---------------------------------------------------------------------------

def to_undirected_binarized(edge_index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """§L.1, Eq. 213 — build the structural graph A_s = I[(A + Aᵀ) > 0], diag = 0.

    "Structural features are computed on an undirected, self-loop-free, binarized
     adjacency matrix A_s." (§L.1)

    Args:
        edge_index: directed entity-entity edges — shape: (2, E)
        num_nodes:  number of entity nodes n

    Returns:
        undirected, de-duplicated, self-loop-free edge index — shape: (2, E_und)
        (each undirected edge appears once as u<v)
    """
    src, dst = edge_index[0], edge_index[1]  # (E,), (E,)
    # Symmetrize: keep an undirected edge whenever A_uv or A_vu is set.
    lo = torch.minimum(src, dst)             # (E,)
    hi = torch.maximum(src, dst)             # (E,)
    keep = lo != hi                          # drop self-loops — Eq. 213 sets diag = 0
    lo, hi = lo[keep], hi[keep]
    # De-duplicate (u, v) pairs.
    key = lo * num_nodes + hi                # (E_keep,) unique per undirected edge
    key_unique = torch.unique(key)
    u = key_unique // num_nodes
    v = key_unique % num_nodes
    return torch.stack([u, v], dim=0)        # (2, E_und)


def _adjacency_sets(edge_index_und: torch.Tensor, num_nodes: int) -> list[set]:
    """Build per-node neighbour sets from an undirected edge index."""
    adj: list[set] = [set() for _ in range(num_nodes)]
    u_list = edge_index_und[0].tolist()
    v_list = edge_index_und[1].tolist()
    for u, v in zip(u_list, v_list):
        adj[u].add(v)
        adj[v].add(u)
    return adj


# ---------------------------------------------------------------------------
# Node-level structural features — §Appendix L.2, Eq. 214-216
# ---------------------------------------------------------------------------

def compute_node_structural_features(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> torch.Tensor:
    """§L.2, Eq. 214 — ϕ(v) = [log(1 + d_v), c_v, κ_v, d̄_N(v)].

    The four components (§L.2):
      log(1 + d_v) — node frequency / hub-ness
      c_v          — local clustering coefficient        (Eq. 215)
      κ_v          — core number (k-core)
      d̄_N(v)      — average neighbour degree             (Eq. 216)

    Returns:
        node structural features — shape: (num_nodes, 4)   [p_n = 4, see App. J]
    """
    edge_und = to_undirected_binarized(edge_index, num_nodes)  # (2, E_und)
    adj = _adjacency_sets(edge_und, num_nodes)
    deg = torch.tensor([len(adj[v]) for v in range(num_nodes)], dtype=torch.float32)

    feats = torch.zeros(num_nodes, 4, dtype=torch.float32)
    feats[:, 0] = torch.log1p(deg)                              # log(1 + d_v)

    # Eq. 215 — clustering coefficient c_v = 2 T_v / (d_v (d_v - 1)).
    for v in range(num_nodes):
        dv = len(adj[v])
        if dv < 2:
            continue
        neigh = adj[v]
        # T_v = number of undirected edges among the neighbours of v.
        tri = 0
        neigh_list = list(neigh)
        for i in range(len(neigh_list)):
            ni = neigh_list[i]
            for j in range(i + 1, len(neigh_list)):
                if neigh_list[j] in adj[ni]:
                    tri += 1
        feats[v, 1] = 2.0 * tri / (dv * (dv - 1))

    # κ_v — core numbers via Batagelj-Zaversnik k-core decomposition.
    feats[:, 2] = _core_numbers(adj, num_nodes).to(torch.float32)

    # Eq. 216 — average neighbour degree.
    for v in range(num_nodes):
        if deg[v] > 0:
            feats[v, 3] = sum(deg[u].item() for u in adj[v]) / deg[v].item()

    return feats  # (num_nodes, 4)


def _core_numbers(adj: list[set], num_nodes: int) -> torch.Tensor:
    """k-core decomposition (Batagelj & Zaversnik, 2003). κ_v = core number of v.

    Not given an equation in the paper — it is the standard definition referenced
    by "κ_v is the core number" (§L.2).
    """
    degree = {v: len(adj[v]) for v in range(num_nodes)}
    # Order vertices by current degree, peel smallest first.
    order = sorted(range(num_nodes), key=lambda v: degree[v])
    position = {v: i for i, v in enumerate(order)}
    core = {v: degree[v] for v in range(num_nodes)}
    processed = [False] * num_nodes
    for v in order:
        processed[v] = True
        for u in adj[v]:
            if not processed[u] and core[u] > core[v]:
                core[u] -= 1
                # Re-sort u toward the front (bucket move).
                order.remove(u)
                idx = position[v] + 1
                while idx < len(order) and core[order[idx]] < core[u]:
                    idx += 1
                order.insert(idx, u)
                for i, w in enumerate(order):
                    position[w] = i
    return torch.tensor([core[v] for v in range(num_nodes)], dtype=torch.long)


# ---------------------------------------------------------------------------
# Edge-pair structural features — §Appendix L.3, Eq. 217-218
# ---------------------------------------------------------------------------

def compute_edge_pair_features(
    query_edge_index: torch.Tensor,
    edge_index: torch.Tensor,
    num_nodes: int,
    eps: float = 1e-8,
) -> torch.Tensor:
    """§L.3, Eq. 217-218 — ψ(u,v) = [|d_u − d_v|, CN(u,v), Jac(u,v)].

    Args:
        query_edge_index: the edges to featurise (the propagation edges) — (2, E)
        edge_index:       all directed entity-entity edges (defines the topology)
        num_nodes:        n
        eps:              ε in the Jaccard denominator (Eq. 218)

    Returns:
        edge-pair features — shape: (E, 3)   [p_e = 3, see App. J]
    """
    edge_und = to_undirected_binarized(edge_index, num_nodes)
    adj = _adjacency_sets(edge_und, num_nodes)
    deg = torch.tensor([len(adj[v]) for v in range(num_nodes)], dtype=torch.float32)

    u_list = query_edge_index[0].tolist()
    v_list = query_edge_index[1].tolist()
    feats = torch.zeros(len(u_list), 3, dtype=torch.float32)
    for i, (u, v) in enumerate(zip(u_list, v_list)):
        feats[i, 0] = torch.abs(deg[u] - deg[v])               # |d_u − d_v|
        common = adj[u] & adj[v]
        union = adj[u] | adj[v]
        feats[i, 1] = float(len(common))                       # CN(u, v)
        feats[i, 2] = len(common) / (len(union) + eps)         # Jac(u, v)
    return feats  # (E, 3)


# ---------------------------------------------------------------------------
# Graph-level summary — §Appendix L.4, Eq. 219-220
# ---------------------------------------------------------------------------

def compute_graph_summary(
    node_features: torch.Tensor,
    num_nodes: int,
    edge_index: torch.Tensor,
) -> torch.Tensor:
    """§L.4, Eq. 219-220 — r_G = [mean_v ϕ(v); std_v ϕ(v); dens(G)].

    Args:
        node_features: ϕ(v) for all nodes — shape: (n, 4)
        num_nodes:     n
        edge_index:    directed entity-entity edges (used to count undirected edges)

    Returns:
        graph-level summary — shape: (9,)   [p_g = 2*4 + 1, see App. J]
    """
    mean = node_features.mean(dim=0)                            # (4,)
    std = node_features.std(dim=0, unbiased=False)              # (4,)
    edge_und = to_undirected_binarized(edge_index, num_nodes)
    m_s = edge_und.shape[1]                                     # # undirected edges
    # Eq. 220 — graph density.
    density = (2.0 * m_s / (num_nodes * (num_nodes - 1))) if num_nodes >= 2 else 0.0
    return torch.cat([mean, std, torch.tensor([density])], dim=0)  # (9,)


def zscore_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """§L.4, Eq. 221 — per-feature z-score; centering-only when std ≈ 0.

    "If the standard deviation of a certain dimension is close to zero, we only
     perform centering to avoid division by an unstable small value." (§L.4)
    """
    mean = x.mean(dim=0, keepdim=True)
    std = x.std(dim=0, unbiased=False, keepdim=True)
    centered = x - mean
    safe = std.clamp_min(eps)
    normalized = centered / safe
    # Where std ≈ 0, fall back to centering only (Eq. 221 special case).
    return torch.where(std > eps, normalized, centered)


# ---------------------------------------------------------------------------
# Message-passing helpers — §Appendix L.6, Eq. 227
# ---------------------------------------------------------------------------

def add_self_loops(
    edge_index: torch.Tensor,
    num_nodes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append a self-loop to every node. Returns (edge_index, is_self_loop mask).

    §L.6 — "Structural gates are used for non-self-loop edges, and unit gates are
    used for self-loops." The mask lets the caller apply g = 1 on self-loops.
    """
    device = edge_index.device
    loops = torch.arange(num_nodes, device=device)
    loop_index = torch.stack([loops, loops], dim=0)              # (2, n)
    full = torch.cat([edge_index, loop_index], dim=1)            # (2, E + n)
    is_self_loop = torch.cat([
        torch.zeros(edge_index.shape[1], dtype=torch.bool, device=device),
        torch.ones(num_nodes, dtype=torch.bool, device=device),
    ])
    return full, is_self_loop


def gcn_normalization(
    edge_index: torch.Tensor,
    num_nodes: int,
    edge_weight: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """§L.6, Eq. 227 — η_uv = w_uv / sqrt(d̃_u · d̃_v),  d̃_v = Σ_u w_uv.

    Args:
        edge_index:  propagation edges INCLUDING self-loops — shape: (2, E_tot)
        num_nodes:   n
        edge_weight: w_uv per edge — shape: (E_tot,). §L.6: "w_uv defaults to 1".

    Returns:
        normalized weights η_uv — shape: (E_tot,)
    """
    src, dst = edge_index[0], edge_index[1]
    if edge_weight is None:
        edge_weight = torch.ones(edge_index.shape[1], device=edge_index.device)
    # d̃_v = Σ over incoming edges of w_uv  (weighted degree with self-loops).
    deg = torch.zeros(num_nodes, device=edge_index.device)
    deg.index_add_(0, dst, edge_weight)                          # (n,)
    deg_inv_sqrt = deg.clamp_min(1e-12).pow(-0.5)                # (n,)
    return deg_inv_sqrt[src] * edge_weight * deg_inv_sqrt[dst]   # (E_tot,)
