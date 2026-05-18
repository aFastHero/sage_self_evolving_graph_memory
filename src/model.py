"""
SAGE — GFM Memory Reader (model architecture)

Paper: https://arxiv.org/abs/2605.12061
Authors: Wang et al. (NeurIPS 2026)

Implements: the Graph-Foundation-Model memory reader of SAGE — soft addressing,
structurally-gated associative propagation, the context-schema dual channel, the
query-conditioned subgraph selector, and entity->document projection.

Section references:
  §4.2 / §App-B.1   — reader formalization                     (Eq. 5-16)
  §4.2 / §App-K     — cognition-inspired structured query planning
  §4.2 / §App-L     — structural features & vector gating       (Eq. 213-230)
  §App-I            — query-conditioned subgraph selector       (Eq. 177-187)
  §App-O.2          — entity->document projection                (Eq. 252-254)

WARNING: SAGE's paper has no hyperparameter table. Every default in ReaderConfig
marked [UNSPEC] is a paper2code guess — see REPRODUCTION_NOTES.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.utils import (
    add_self_loops,
    compute_edge_pair_features,
    compute_graph_summary,
    compute_node_structural_features,
    gcn_normalization,
    zscore_normalize,
)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class ReaderConfig:
    """All GFM-reader hyperparameters. Mirrors the `reader:` block of base.yaml.

    Values are from SAGE (arXiv 2605.12061) unless marked [UNSPEC] / [PARTIAL].
    """
    # Dimensions of the external encoders feeding the reader.
    query_embed_dim: int = 64      # dim of Emb(q) from the text encoder (caller-set)
    node_static_dim: int = 64      # dim of x_e, the "solidified long-term memory" (§4.2)

    # Propagation backbone — §4.2 / §App-L
    hidden_dim: int = 256          # [UNSPEC] propagation hidden dim `d`
    num_layers: int = 3            # [UNSPEC] propagation layers `L`
    gate_residual_delta: float = 0.1   # §App-L.5, Eq. 226 — "δ = 0.1"
    gate_encode_dim: int = 32      # [UNSPEC] structural-feature encoding dim `d_g`
    gate_hidden_dim: int = 64      # [UNSPEC] gating-MLP hidden width `h_g`
    layernorm_eps: float = 1e-5    # [UNSPEC] — PyTorch default

    # Soft addressing — §4.2, Eq. 1 / 7 / 8
    soft_address_weights: tuple = (1.0, 1.0, 1.0, 1.0, 1.0, 1.0)  # [UNSPEC] λ1..λ6
    soft_address_temp: float = 1.0     # [UNSPEC] T0 (Eq. 7)
    init_rep_eta: float = 0.5          # [PARTIAL] η — Eq. 8 gives only 0<=η<=1

    # Context-schema dual channel — §4.2, Eq. 16
    num_schema_bases: int = 8          # [UNSPEC] K — schema prompt bases
    schema_prompt_temp: float = 1.0    # [UNSPEC] T_p
    context_schema_beta: float = 1.0   # [UNSPEC] β_sch

    # Query-conditioned subgraph selector — §App-I, Eq. 177-182
    selector_temp: float = 1.0         # [UNSPEC] T_s (Eq. 178)
    selector_fuse_lambda: float = 1.0  # [UNSPEC] λ_s (Eq. 182)
    selector_threshold: float = 0.5    # [UNSPEC] τ_π (Eq. 180)

    # Entity->document projection — §App-O.2, Eq. 252-254
    doc_scoring_mode: str = "idf_topk"  # [PARTIAL] {raw,topk,idf,idf_topk}
    doc_topk_entities: int = 20         # [UNSPEC] K_e
    init_entities_weight: bool = True   # §App-O.2 — enabled by the authors

    numerical_eps: float = 1e-8         # [UNSPEC] ε

    @classmethod
    def from_yaml_dict(cls, cfg: dict) -> "ReaderConfig":
        """Build a ReaderConfig from the `reader:` block of base.yaml."""
        r = cfg["reader"]
        return cls(
            query_embed_dim=r["query_embed_dim"],
            node_static_dim=r["node_static_dim"],
            hidden_dim=r["hidden_dim"],
            num_layers=r["num_layers"],
            gate_residual_delta=r["gate_residual_delta"],
            gate_encode_dim=r["gate_encode_dim"],
            gate_hidden_dim=r["gate_hidden_dim"],
            layernorm_eps=r["layernorm_eps"],
            soft_address_weights=tuple(r["soft_address_weights"]),
            soft_address_temp=r["soft_address_temp"],
            init_rep_eta=r["init_rep_eta"],
            num_schema_bases=r["num_schema_bases"],
            schema_prompt_temp=r["schema_prompt_temp"],
            context_schema_beta=r["context_schema_beta"],
            selector_temp=r["selector_temp"],
            selector_fuse_lambda=r["selector_fuse_lambda"],
            selector_threshold=r["selector_threshold"],
            doc_scoring_mode=r["doc_scoring_mode"],
            doc_topk_entities=r["doc_topk_entities"],
            init_entities_weight=r["init_entities_weight"],
            numerical_eps=r["numerical_eps"],
        )


def _mlp_2layer(in_dim: int, hidden: int, out_dim: int) -> nn.Sequential:
    """A 2-layer MLP. §App-L.5 — "The encoders E_n, E_p, E_g are all two-layer MLPs."""
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Linear(hidden, out_dim))


# ---------------------------------------------------------------------------
# Soft addressing — §4.2, Eq. 1 / 7 / 8
# ---------------------------------------------------------------------------

class SoftAddressing(nn.Module):
    """§4.2 — Soft Addressing and Pre-activation of Memory Fragments.

    "we treat the calculation of the query-conditioned entry score s_e(q) as a
     comprehensive assessment of the stimulus intensity across different Memory
     Engrams" (§4.2, Eq. 1)

    The six per-entity signals in Eq. 1 — Exact, Alias, pseudo-query cosine, Type,
    hard-Constraint, and entity-Linking — depend on external NER / entity-linking /
    text-embedding models (out of scope, see REPRODUCTION_NOTES.md). This module
    receives them already computed, as a (n, 6) tensor, and implements the
    *combination* Eq. 1 + the activation Eq. 7 + the initial representation Eq. 8.
    """

    # Type of the registered buffer below. `register_buffer` is not a syntactic
    # assignment, so without this annotation a type checker resolves the
    # attribute through nn.Module.__getattr__ (-> `Tensor | Module`).
    lambda_weights: torch.Tensor

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        # [UNSPEC] Eq. 1 gives λ1..λ6 as symbols only — not learnable here, fixed
        # from config. Alternative: make them nn.Parameter (learnable weighting).
        self.register_buffer(
            "lambda_weights", torch.tensor(config.soft_address_weights, dtype=torch.float32)
        )
        # Eq. 8 — W_q projects Emb(q); W_x projects the static entity memory x_e.
        self.W_q = nn.Linear(config.query_embed_dim, config.hidden_dim, bias=False)
        self.W_x = nn.Linear(config.node_static_dim, config.hidden_dim, bias=False)

    def forward(
        self,
        addressing_signals: torch.Tensor,  # (n, 6) — the six cues of Eq. 1
        query_embedding: torch.Tensor,     # (query_embed_dim,) — Emb(q)
        node_static_features: torch.Tensor,  # (n, node_static_dim) — x_e
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            h0:  initial node representations — shape: (n, hidden_dim)   [Eq. 8]
            p0:  initial activation distribution — shape: (n,)           [Eq. 7]
        """
        # Eq. 1 — s_e(q) = Σ_i λ_i · signal_i(e).
        s_e = addressing_signals @ self.lambda_weights              # (n,)

        # Eq. 7 — p0(e|q) = softmax(s_e / T0) with temperature T0.
        p0 = F.softmax(s_e / self.config.soft_address_temp, dim=0)  # (n,)

        # Eq. 8 — h0_e = p0(e|q)^η · W_q·Emb(q) + W_x·x_e,  0 <= η <= 1.
        wq_q = self.W_q(query_embedding)                            # (hidden_dim,)
        wx_x = self.W_x(node_static_features)                       # (n, hidden_dim)
        recall = p0.clamp_min(self.config.numerical_eps).pow(self.config.init_rep_eta)
        h0 = recall.unsqueeze(-1) * wq_q.unsqueeze(0) + wx_x        # (n, hidden_dim)
        return h0, p0


# ---------------------------------------------------------------------------
# Structural gate — §App-L.5, Eq. 222-226
# ---------------------------------------------------------------------------

class StructuralGate(nn.Module):
    """§App-L.5, Eq. 222-226 — per-edge vector gate g^l_uv for one propagation layer.

    z^l_uv = [E_n(ϕ̄(u)); E_n(ϕ̄(v)); E_p(ψ̄(u,v)); E_g(r̄_G)]   (Eq. 225)
    g^l_uv = 1 + δ·tanh(MLP_g(z^l_uv)),  δ = 0.1                  (Eq. 226)

    The last layer of MLP_g is zero-initialised so g = 1 at the start of training
    (§App-L.5) — "the model does not destroy the original propagation scale".
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        dg = config.gate_encode_dim
        # §App-L.5 — E_n / E_p / E_g are two-layer MLPs over the 4/3/9-dim features.
        self.encode_node = _mlp_2layer(4, dg, dg)   # ϕ(v) is 4-dim  (Eq. 214)
        self.encode_pair = _mlp_2layer(3, dg, dg)   # ψ(u,v) is 3-dim (Eq. 217)
        self.encode_graph = _mlp_2layer(9, dg, dg)  # r_G is 9-dim    (Eq. 219)
        # Eq. 226 — MLP_g maps z (= 4·dg) to a gate vector of size hidden_dim.
        # §App-L.5 — the last layer is zero-initialised so initially g^l_uv = 1.
        # Keep a typed `nn.Linear` reference for the init: indexing a Sequential
        # (`self.gate_mlp[-1]`) is typed as a bare `Module`, which loses `.weight`
        # and `.bias`.
        gate_out = nn.Linear(config.gate_hidden_dim, config.hidden_dim)
        assert isinstance(gate_out.bias, torch.Tensor)   # bias=True -> a real Tensor
        nn.init.zeros_(gate_out.weight)
        nn.init.zeros_(gate_out.bias)
        self.gate_mlp = nn.Sequential(
            nn.Linear(4 * dg, config.gate_hidden_dim),
            nn.ReLU(),
            gate_out,
        )

    def forward(
        self,
        node_feats: torch.Tensor,    # (n, 4)  — normalized ϕ̄
        edge_index: torch.Tensor,    # (2, E)  — the structural (non-self-loop) edges
        edge_feats: torch.Tensor,    # (E, 3)  — normalized ψ̄
        graph_summary: torch.Tensor,  # (9,)   — normalized r̄_G
    ) -> torch.Tensor:
        """Returns the gate vectors g^l_uv — shape: (E, hidden_dim)."""
        src, dst = edge_index[0], edge_index[1]
        enc_u = self.encode_node(node_feats[src])    # (E, dg)
        enc_v = self.encode_node(node_feats[dst])    # (E, dg)
        enc_p = self.encode_pair(edge_feats)         # (E, dg)
        enc_g = self.encode_graph(graph_summary)     # (dg,)
        enc_g = enc_g.unsqueeze(0).expand(enc_u.shape[0], -1)  # (E, dg)
        z = torch.cat([enc_u, enc_v, enc_p, enc_g], dim=-1)    # (E, 4·dg)  [Eq. 225]
        # Eq. 226 — g = 1 + δ·tanh(MLP_g(z)).
        return 1.0 + self.config.gate_residual_delta * torch.tanh(self.gate_mlp(z))


# ---------------------------------------------------------------------------
# Gated message-passing layer — §4.2 / §App-L.6, Eq. 14-15 / 227-230
# ---------------------------------------------------------------------------

class GatedMessagePassingLayer(nn.Module):
    """§4.2, Eq. 14-15 — one layer of structurally-gated associative propagation.

    m^l_{u→v} = η_uv · g^l_uv ⊙ W^l_m h^{l-1}_u                          (Eq. 14)
    h^l_v     = LayerNorm( h^{l-1}_v + PReLU( b^l + Σ_{u∈N(v)} m^l_{u→v} ) )  (Eq. 15)

    NOTE — equation conflict. §App-L.6 Eq. 229 writes the update as a generic
    `σ(b + Σ m)` without the within-layer residual / LayerNorm / PReLU named in
    Eq. 15. We follow the more specific main-text Eq. 15. See REPRODUCTION_NOTES.md.
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        d = config.hidden_dim
        self.W_m = nn.Linear(d, d, bias=False)              # W^l_m  (Eq. 14)
        self.bias = nn.Parameter(torch.zeros(d))            # b^l    (Eq. 15)
        self.prelu = nn.PReLU(num_parameters=d)             # §4.2 — PReLU
        self.norm = nn.LayerNorm(d, eps=config.layernorm_eps)

    def forward(
        self,
        h: torch.Tensor,            # (n, d)        — h^{l-1}
        edge_index: torch.Tensor,   # (2, E_tot)    — propagation edges + self-loops
        eta: torch.Tensor,          # (E_tot,)      — GCN weights η_uv  (Eq. 227)
        gate: torch.Tensor,         # (E_tot, d)    — g^l_uv (=1 on self-loops)
        schema_prompt: Optional[torch.Tensor] = None,  # (d,) — schema channel only
    ) -> torch.Tensor:
        """Returns h^l — shape: (n, d)."""
        src, dst = edge_index[0], edge_index[1]
        wh = self.W_m(h)                                    # (n, d)
        # Eq. 14 — per-edge gated message.
        msg = eta.unsqueeze(-1) * gate * wh[src]            # (E_tot, d)
        # Σ_{u∈N(v)} m^l_{u→v} via scatter-add over destination nodes.
        agg = torch.zeros_like(h).index_add_(0, dst, msg)   # (n, d)
        pre = self.bias + agg                               # (n, d)  — b^l + Σ m
        if schema_prompt is not None:
            # [PARTIAL] §4.2 says the schema channel "propagates based on schema
            # prompts" but does not pin the injection form. We add the layer's
            # P^l_schema vector additively to the pre-activation. Alternatives:
            # concatenation, FiLM-style modulation. See REPRODUCTION_NOTES.md.
            pre = pre + schema_prompt.unsqueeze(0)          # (n, d)
        # Eq. 15 — within-layer residual + PReLU + LayerNorm.
        return self.norm(h + self.prelu(pre))               # (n, d)


# ---------------------------------------------------------------------------
# Schema prompt bank — §4.2, "Target Graph Calibration and Cross-graph Priors"
# ---------------------------------------------------------------------------

class SchemaPromptBank(nn.Module):
    """§4.2 — cross-graph structural prompt bases {P^l_j}_{j=1}^K.

    "the schema prior channel maintains a set of cross-graph structural prompt
     bases ... used to encode stable reading habits formed during multi-graph
     training" (§4.2)

    ω^l_j = softmax_j(a^l / T_p),   P^l_schema = Σ_j ω^l_j P^l_j

    [PARTIAL] The paper does not define what `a^l` attends to. We make it a
    learnable per-layer logit vector (the simplest reading: stable, query-agnostic
    "reading habits"). A query-conditioned `a^l` is a plausible alternative.
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        K, L, d = config.num_schema_bases, config.num_layers, config.hidden_dim
        self.bases = nn.Parameter(torch.randn(L, K, d) * 0.02)   # P^l_j
        self.mix_logits = nn.Parameter(torch.zeros(L, K))        # a^l

    def forward(self) -> list[torch.Tensor]:
        """Returns the per-layer mixed prompt P^l_schema — list of L tensors (d,)."""
        # ω^l = softmax(a^l / T_p).
        omega = F.softmax(self.mix_logits / self.config.schema_prompt_temp, dim=-1)
        prompts = []
        for layer in range(self.config.num_layers):
            # P^l_schema = Σ_j ω^l_j P^l_j.
            p_schema = (omega[layer].unsqueeze(-1) * self.bases[layer]).sum(dim=0)
            prompts.append(p_schema)                              # (d,)
        return prompts


# ---------------------------------------------------------------------------
# Gated GNN stack — §4.2, the F_gate / F_prompt propagators
# ---------------------------------------------------------------------------

class GatedGNN(nn.Module):
    """A stack of `num_layers` GatedMessagePassingLayers.

    Used twice in the reader:
      - as F_gate   — the context-calibration channel (§4.2)  → schema_prompts=None
      - as F_prompt — the schema-prior channel       (§4.2)  → schema_prompts given
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        self.gates = nn.ModuleList(StructuralGate(config) for _ in range(config.num_layers))
        self.layers = nn.ModuleList(
            GatedMessagePassingLayer(config) for _ in range(config.num_layers)
        )

    def forward(
        self,
        h0: torch.Tensor,                # (n, d)     — H̃^(0) (after feature prompt)
        struct_edge_index: torch.Tensor,  # (2, E_s)  — structural propagation edges
        node_feats: torch.Tensor,        # (n, 4)     — normalized ϕ̄
        edge_feats: torch.Tensor,        # (E_s, 3)   — normalized ψ̄
        graph_summary: torch.Tensor,     # (9,)       — normalized r̄_G
        num_nodes: int,
        schema_prompts: Optional[list[torch.Tensor]] = None,
    ) -> torch.Tensor:
        """Returns final node representations — shape: (n, d)."""
        # Propagation edge set = structural edges + self-loops (§App-L.6).
        # The self-loop mask is unused here — self-loops are the last `num_nodes`
        # edges, so `gate_full[:n_struct]` below addresses them by position.
        edge_full, _ = add_self_loops(struct_edge_index, num_nodes)
        eta = gcn_normalization(edge_full, num_nodes)              # (E_tot,)  [Eq. 227]
        n_struct = struct_edge_index.shape[1]

        h = h0
        h_prev = h0
        for layer_idx in range(self.config.num_layers):
            # §App-L.6 — structural gates on real edges, unit gates on self-loops.
            g_struct = self.gates[layer_idx](
                node_feats, struct_edge_index, edge_feats, graph_summary
            )  # (E_s, d)
            gate_full = torch.ones(
                edge_full.shape[1], self.config.hidden_dim, device=h.device
            )
            gate_full[:n_struct] = g_struct                        # self-loops keep 1
            sp = None if schema_prompts is None else schema_prompts[layer_idx]
            h = self.layers[layer_idx](h, edge_full, eta, gate_full, sp)  # (n, d)
            # Eq. 230 — inter-layer residual H^l ← H^l + H^{l-1} for l > 1.
            if layer_idx > 0:
                h = h + h_prev
            h_prev = h
        return h


# ---------------------------------------------------------------------------
# Query-conditioned subgraph selector — §App-I, Eq. 177-183
# ---------------------------------------------------------------------------

class SubgraphSelector(nn.Module):
    """§App-I — query-conditioned subgraph selector.

    u_e = W_n h_e,  v_q = W_s z_q                                  (Eq. 177)
    ζ_e(q) = u_eᵀ v_q / T_s                                        (Eq. 178)
    π_e(q) = sigmoid(ζ_e(q))                                       (Eq. 179)
    a_final_e(q) = a_e(q) + λ_s ζ_e(q)                             (Eq. 182)
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        d = config.hidden_dim
        # §App-I — "In our implementation, we set d_s = d".
        self.W_n = nn.Linear(d, d, bias=False)   # node-side projection (Eq. 177)
        self.W_s = nn.Linear(d, d, bias=False)   # query-side projection (Eq. 177)

    def forward(
        self,
        node_repr: torch.Tensor,   # (n, d)  — h_e after propagation
        query_repr: torch.Tensor,  # (d,)    — z_q
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns:
            zeta:  selection logits ζ_e(q) — shape: (n,)   [Eq. 178]
            pi:    selection probs π_e(q)  — shape: (n,)   [Eq. 179]
        """
        u = self.W_n(node_repr)                  # (n, d)
        v = self.W_s(query_repr)                 # (d,)
        zeta = (u @ v) / self.config.selector_temp   # (n,)  — Eq. 178
        pi = torch.sigmoid(zeta)                 # (n,)  — Eq. 179
        return zeta, pi

    def subgraph_representation(
        self,
        node_repr: torch.Tensor,  # (n, d)
        pi: torch.Tensor,         # (n,)
    ) -> torch.Tensor:
        """§App-I, Eq. 183 — π-weighted soft-subgraph centre h̄_π(q)."""
        num = (pi.unsqueeze(-1) * node_repr).sum(dim=0)      # (d,)
        den = pi.sum() + self.config.numerical_eps
        return num / den                                     # (d,)  — Eq. 183


# ---------------------------------------------------------------------------
# Entity -> document projection — §App-O.2, Eq. 252-254
# ---------------------------------------------------------------------------

class EntityToDocumentProjection(nn.Module):
    """§App-O.2 — project entity scores onto documents via the sparse matrix M.

    s̃_e per Eq. 253 (one of raw / topk / idf / idf_topk), then s_d = Mᵀ s̃_e (Eq. 254).
    `init_entities_weight` (§App-O.2) down-weights high-frequency entities by 1/f(e).
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config

    def forward(
        self,
        entity_scores: torch.Tensor,        # (n,)      — s_e
        entity_doc_matrix: torch.Tensor,    # (n, ND)   — M, Mij ∈ {0,1}
        idf_weights: Optional[torch.Tensor] = None,  # (n,) — w_idf
    ) -> torch.Tensor:
        """Returns document scores s_d — shape: (ND,)   [Eq. 254]."""
        mode = self.config.doc_scoring_mode
        s = entity_scores

        # §App-O.2 — init_entities_weight: apply 1/f(e) before scoring/projection,
        # f(e) = document frequency of entity e.
        if self.config.init_entities_weight:
            doc_freq = entity_doc_matrix.sum(dim=1).clamp_min(1.0)   # f(e), (n,)
            s = s / doc_freq

        # Eq. 253 — four document-scoring modes.
        if mode in ("topk", "idf_topk"):
            s = self._mask_topk(s, self.config.doc_topk_entities)    # MTop-k(s_e)
        if mode in ("idf", "idf_topk"):
            if idf_weights is None:
                raise ValueError("doc_scoring_mode requires idf_weights (w_idf).")
            s = idf_weights * s                                      # w_idf ⊙ s_e
        # mode == "raw" leaves s unchanged.

        # Eq. 254 — s_d = Mᵀ s̃_e.
        return entity_doc_matrix.transpose(0, 1) @ s                 # (ND,)

    @staticmethod
    def _mask_topk(scores: torch.Tensor, k: int) -> torch.Tensor:
        """MTop-k(s_e) — keep the k largest entity scores, zero the rest (Eq. 253)."""
        k = min(k, scores.numel())
        masked = torch.zeros_like(scores)
        topk = torch.topk(scores, k)
        masked[topk.indices] = topk.values
        return masked


# ---------------------------------------------------------------------------
# Full reader — §4.2, composes everything
# ---------------------------------------------------------------------------

class SAGEReader(nn.Module):
    """§4.2 — the SAGE GFM memory reader R_ϕ.

    Composed of:
      - SoftAddressing            (§4.2, Eq. 1/7/8)
      - GatedGNN  ×2              (context channel F_gate + schema channel F_prompt)
      - SchemaPromptBank          (§4.2, schema prior)
      - SubgraphSelector          (§App-I)
      - EntityToDocumentProjection(§App-O.2)

    "The memory reader R_ϕ ... softly locates query-relevant entities, propagates
     evidence signals through relational structures, and projects the activated
     entity-level information back to memory fragments." (§4)
    """

    def __init__(self, config: ReaderConfig):
        super().__init__()
        self.config = config
        self.soft_addressing = SoftAddressing(config)
        # §4.2 — feature prompt p_f for "lightweight calibration": h̃0 = p_f ⊙ h0.
        # init = 1 so it starts as identity.
        self.feature_prompt = nn.Parameter(torch.ones(config.hidden_dim))
        self.context_channel = GatedGNN(config)   # F_gate  — current-graph calibration
        self.schema_channel = GatedGNN(config)    # F_prompt — cross-graph schema prior
        self.schema_bank = SchemaPromptBank(config)
        # z_q — "query representation output by the query encoder and then linearly
        # projected" (§App-I). Project Emb(q) into the d-dim scoring space.
        self.query_proj = nn.Linear(config.query_embed_dim, config.hidden_dim, bias=False)
        self.selector = SubgraphSelector(config)
        self.doc_projection = EntityToDocumentProjection(config)

    def forward(
        self,
        entity_edge_index: torch.Tensor,    # (2, E)        — entity-entity edges E_EE
        addressing_signals: torch.Tensor,   # (n, 6)        — soft-addressing cues
        query_embedding: torch.Tensor,      # (query_embed_dim,) — Emb(q)
        node_static_features: torch.Tensor,  # (n, node_static_dim) — x_e
        entity_doc_matrix: torch.Tensor,    # (n, ND)       — M (entity-document)
        idf_weights: Optional[torch.Tensor] = None,  # (n,) — w_idf
    ) -> dict:
        """Forward pass following §4.2 (soft-address → propagate → score → project).

        Returns a dict with:
            entity_logits  : (n,)  — a_final_e(q), used for ranking entities (Eq. 182)
            entity_probs   : (n,)  — p_ϕ(e|q) = softmax(entity_logits)        (Eq. 6)
            selection_probs: (n,)  — π_e(q)                                   (Eq. 179)
            selection_logits:(n,)  — ζ_e(q)                                   (Eq. 178)
            doc_scores     : (ND,) — p_ϕ(d|q,G,D) ranking scores              (Eq. 254)
            node_repr      : (n,d) — fused entity representation H(q,G)       (Eq. 16)
            subgraph_nodes : (n,)  bool — query-activated subgraph V_q        (Eq. 180)
        """
        num_nodes = node_static_features.shape[0]

        # --- 1. Soft addressing (Eq. 1/7/8) -> initial node states h0. ---
        # p0 (the initial activation distribution) is not needed downstream — the
        # propagated representations carry the activation forward.
        h0, _ = self.soft_addressing(
            addressing_signals, query_embedding, node_static_features
        )  # h0: (n, d)

        # --- 2. Feature-prompt calibration (§4.2): h̃0 = p_f ⊙ h0. ---
        h_tilde = self.feature_prompt.unsqueeze(0) * h0          # (n, d)

        # --- 3. Structural features (§App-L), normalized per graph (Eq. 221). ---
        raw_node_feats = compute_node_structural_features(entity_edge_index, num_nodes)  # (n,4)
        node_feats = zscore_normalize(raw_node_feats, self.config.numerical_eps)
        # Propagation edges are symmetrized (writer env builds forward+reverse, §O.2).
        struct_edges = torch.cat(
            [entity_edge_index, entity_edge_index.flip(0)], dim=1
        )  # (2, 2E)
        edge_feats = compute_edge_pair_features(
            struct_edges, entity_edge_index, num_nodes, self.config.numerical_eps
        )  # (2E, 3)
        edge_feats = zscore_normalize(edge_feats, self.config.numerical_eps)
        # [PARTIAL] Eq. 221 normalizes r_G over *training graphs*; here we pass it
        # raw (built from the un-normalized ϕ) and let E_g adapt. See REPRODUCTION_NOTES.md.
        graph_summary = compute_graph_summary(raw_node_feats, num_nodes, entity_edge_index)  # (9,)

        # --- 4. Context channel F_gate — gated propagation on the current graph. ---
        h_ctx = self.context_channel(
            h_tilde, struct_edges, node_feats, edge_feats, graph_summary, num_nodes,
            schema_prompts=None,
        )  # (n, d)  — H_ctx

        # --- 5. Schema channel F_prompt — propagation with cross-graph prompts. ---
        schema_prompts = self.schema_bank()                      # list[L] of (d,)
        h_sch = self.schema_channel(
            h_tilde, struct_edges, node_feats, edge_feats, graph_summary, num_nodes,
            schema_prompts=schema_prompts,
        )  # (n, d)  — H_sch

        # --- 6. Fuse the two channels (Eq. 16): H = H_ctx + β_sch · H_sch. ---
        node_repr = h_ctx + self.config.context_schema_beta * h_sch  # (n, d)

        # --- 7. Entity scoring (Eq. 198): a_e(q) = h_eᵀ z_q. ---
        z_q = self.query_proj(query_embedding)                   # (d,)
        a_e = node_repr @ z_q                                    # (n,)

        # --- 8. Subgraph selector (Eq. 178/179/182). ---
        zeta, pi = self.selector(node_repr, z_q)
        a_final = a_e + self.config.selector_fuse_lambda * zeta  # (n,)  — Eq. 182

        # --- 9. Entity -> document projection (Eq. 254). ---
        doc_scores = self.doc_projection(a_final, entity_doc_matrix, idf_weights)  # (ND,)

        return {
            "entity_logits": a_final,
            "entity_probs": F.softmax(a_final, dim=0),           # p_ϕ(e|q)  (Eq. 6)
            "selection_logits": zeta,
            "selection_probs": pi,
            "doc_scores": doc_scores,
            "node_repr": node_repr,
            # Eq. 180 — discrete query-activated subgraph V_q at inference.
            "subgraph_nodes": pi > self.config.selector_threshold,
        }

    def __repr__(self) -> str:
        total = sum(p.numel() for p in self.parameters())
        return (
            f"SAGEReader(hidden_dim={self.config.hidden_dim}, "
            f"num_layers={self.config.num_layers}, "
            f"schema_bases={self.config.num_schema_bases}, params={total:,})"
        )
