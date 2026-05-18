"""
SAGE — Reader losses & pretraining objective

Paper: https://arxiv.org/abs/2605.12061
Implements: the GFM reader's two-stage training objective and the subgraph-selector
regularizers.

Section references:
  §App-M  — GraphCL pretraining objective & augmented views   (Eq. 233-238)
  §App-N  — supervised fine-tuning objective                  (Eq. 239-244)
  §App-I  — query-conditioned subgraph-selector regularizers  (Eq. 183-187)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


# ===========================================================================
# Stage 1 — GraphCL pretraining (§App-M)
# ===========================================================================

class FeatureAlignmentLayer(nn.Module):
    """§App-M.3, Eq. 238 — optional feature-alignment layer.

    Align(x) = Dropout( LayerNorm( PReLU( W_a x + b_a ) ) )

    "W_a is initialized as the identity matrix, and b_a is initialized as zero.
     Therefore, this layer is initially an approximately identity transformation"
     (§App-M.3)
    """

    def __init__(self, dim: int, dropout: float = 0.1, layernorm_eps: float = 1e-5):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        # §App-M.3 — identity / zero initialisation.
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.prelu = nn.PReLU(num_parameters=dim)
        self.norm = nn.LayerNorm(dim, eps=layernorm_eps)
        self.dropout = nn.Dropout(dropout)  # [UNSPEC] dropout rate not stated

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (n, dim) -> (n, dim)."""
        return self.dropout(self.norm(self.prelu(self.linear(x))))


def augment_graph(
    edge_index: torch.Tensor,   # (2, E)
    node_features: torch.Tensor,  # (n, d_x)
    edge_drop: float = 0.2,
    feature_mask: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """§App-M.1 — construct one augmented view (G_j, X_j) = A_j(G_0, X_0).

    "The augmentation types include edge perturbation, feature masking, node
     perturbation, and subgraph sampling." (§App-M.1)

    [UNSPEC] The paper names the augmentation families but gives no rates. We
    implement edge dropping + feature masking with config-provided rates.
    """
    # Edge perturbation — drop each edge with probability `edge_drop`.
    keep = torch.rand(edge_index.shape[1], device=edge_index.device) >= edge_drop
    aug_edges = edge_index[:, keep]
    # Feature masking — zero each feature dimension with probability `feature_mask`.
    mask = (torch.rand_like(node_features) >= feature_mask).float()
    aug_features = node_features * mask
    return aug_edges, aug_features


class GraphCLPretrainLoss(nn.Module):
    """§App-M.2, Eq. 235-237 — graph-level contrastive pretraining objective.

    Graph readout (Eq. 235):  c_j = sigmoid( mean_v H_{j,v} )
    Bilinear discriminator (Eq. 236):  D(c, h) = hᵀ W_D c
    Loss (Eq. 237):
        L_GCL = (1/2) Σ_{j=1,2} [ BCE(D(c_j, H_0), 1) + BCE(D(c_j, H_-), 0) ]

    H_0   — node reps of the original view
    H_1,2 — node reps of two augmented views (the readouts c_1, c_2 come from these)
    H_-   — node reps of the negative feature view (shuffled / replaced features)
    """

    def __init__(self, hidden_dim: int):
        super().__init__()
        # W_D — the bilinear discriminator matrix (Eq. 236).
        self.discriminator = nn.Bilinear(hidden_dim, hidden_dim, 1, bias=False)

    def _readout(self, node_repr: torch.Tensor) -> torch.Tensor:
        """Eq. 235 — c_j = sigmoid(mean_v H_{j,v}). node_repr: (n, d) -> (d,)."""
        return torch.sigmoid(node_repr.mean(dim=0))

    def _discriminate(self, c: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """Eq. 236 — D(c, h) = hᵀ W_D c for every node h. Returns (n,) logits."""
        c_expanded = c.unsqueeze(0).expand(h.shape[0], -1)   # (n, d)
        return self.discriminator(h, c_expanded).squeeze(-1)  # (n,)

    def forward(
        self,
        h0: torch.Tensor,         # (n, d) — original view node reps
        h1: torch.Tensor,         # (n, d) — augmented view 1
        h2: torch.Tensor,         # (n, d) — augmented view 2
        h_neg: torch.Tensor,      # (n, d) — negative feature view
    ) -> torch.Tensor:
        """Returns the scalar L_GCL (Eq. 237)."""
        total = h0.new_zeros(())
        for h_aug in (h1, h2):
            c_j = self._readout(h_aug)                       # (d,)  — Eq. 235
            pos_logits = self._discriminate(c_j, h0)         # (n,)  — D(c_j, H_0)
            neg_logits = self._discriminate(c_j, h_neg)      # (n,)  — D(c_j, H_-)
            # BCE(D(c_j, H_0), 1) + BCE(D(c_j, H_-), 0).
            total = total + F.binary_cross_entropy_with_logits(
                pos_logits, torch.ones_like(pos_logits)
            )
            total = total + F.binary_cross_entropy_with_logits(
                neg_logits, torch.zeros_like(neg_logits)
            )
        return 0.5 * total                                   # Eq. 237 prefactor 1/2


# ===========================================================================
# Stage 2 — supervised fine-tuning (§App-N)
# ===========================================================================

def weighted_bce_entity_loss(
    entity_logits: list[torch.Tensor],   # per sample: (n_b,) — a_{b,e}
    entity_labels: list[torch.Tensor],   # per sample: (n_b,) — y_{b,e} ∈ {0,1}
    adversarial_temp: float = 0.0,
    eps: float = 1e-8,
) -> torch.Tensor:
    """§App-N.1, Eq. 239-240 — weighted binary cross-entropy over entities.

    L_bce = (1/B) Σ_b [ Σ_e w_{b,e} BCEWithLogits(a_{b,e}, y_{b,e}) / (Σ_e w_{b,e}+ε) ]

    Positive weights are uniform within the positive set. Negative weights (Eq. 240):
      - if T_a > 0: w⁻_{b,e} = softmax over negatives of a_{b,e}/T_a  (hard-negative focus)
      - if T_a = 0: uniform over negatives
    """
    per_sample = []
    for logits, labels in zip(entity_logits, entity_labels):
        bce = F.binary_cross_entropy_with_logits(
            logits, labels.float(), reduction="none"
        )  # (n_b,)
        weights = torch.zeros_like(logits)
        pos_mask = labels > 0.5
        neg_mask = ~pos_mask
        # Positive weights — uniform within the positive set (§App-N.1).
        if pos_mask.any():
            weights[pos_mask] = 1.0 / pos_mask.sum().clamp_min(1)
        # Negative weights — Eq. 240.
        if neg_mask.any():
            if adversarial_temp > 0:
                neg_logits = logits[neg_mask] / adversarial_temp
                weights[neg_mask] = F.softmax(neg_logits, dim=0)
            else:
                weights[neg_mask] = 1.0 / neg_mask.sum().clamp_min(1)
        per_sample.append((weights * bce).sum() / (weights.sum() + eps))
    return torch.stack(per_sample).mean()                    # (1/B) Σ_b


def multi_positive_list_loss(
    entity_logits: list[torch.Tensor],   # per sample: (n_b,) — a_{b,e}
    entity_labels: list[torch.Tensor],   # per sample: (n_b,) — y_{b,e}
    eps: float = 1e-8,
) -> torch.Tensor:
    """§App-N.2, Eq. 241-242 — multi-positive list cross-entropy.

    p_{b,e} = sigmoid(a_{b,e}) / (Σ_v sigmoid(a_{b,v}) + ε)             (Eq. 241)
    L_list  = -(1/|B+|) Σ_{b∈B+} (1/|Y_E(q_b)|) Σ_{e∈Y_E(q_b)} log(p_{b,e}+ε)  (Eq. 242)

    "Samples with empty supporting-entity sets are skipped." (§App-N.2)
    """
    losses = []
    for logits, labels in zip(entity_logits, entity_labels):
        pos_mask = labels > 0.5
        if not pos_mask.any():
            continue                                         # skip empty-positive samples
        probs = torch.sigmoid(logits)
        p = probs / (probs.sum() + eps)                      # (n_b,)  — Eq. 241
        # mean over the positive (supporting) entities of -log p.
        losses.append(-torch.log(p[pos_mask] + eps).mean())
    if not losses:
        return entity_logits[0].new_zeros(())
    return torch.stack(losses).mean()                        # -(1/|B+|) Σ


def entity_finetuning_loss(
    entity_logits: list[torch.Tensor],
    entity_labels: list[torch.Tensor],
    lambda_bce: float = 0.3,
    lambda_list: float = 0.7,
    adversarial_temp: float = 0.0,
    eps: float = 1e-8,
) -> dict:
    """§App-N, Eq. 243 — L_ent = λ_bce L_bce + λ_list L_list, (λ_bce, λ_list)=(0.3, 0.7)."""
    l_bce = weighted_bce_entity_loss(entity_logits, entity_labels, adversarial_temp, eps)
    l_list = multi_positive_list_loss(entity_logits, entity_labels, eps)
    total = lambda_bce * l_bce + lambda_list * l_list
    return {"total": total, "bce": l_bce, "list": l_list}


def document_supervision_loss(
    entity_logits: list[torch.Tensor],       # per sample: (n_b,) — a_b
    entity_doc_matrices: list[torch.Tensor],  # per sample: (n_b, ND_b) — M
    doc_labels: list[torch.Tensor],          # per sample: (ND_b,) — z_{b,i}
) -> torch.Tensor:
    """§App-N.3, Eq. 244 — optional document-level supervision.

    Project entity logits to document logits S̃_b = a_bᵀ M, then weighted BCE
    against the supporting-document mask z_{b,i}.

    "if it is not enabled, training is entirely driven by the entity-level support
     set" (§App-N.3) — controlled by reader_loss.use_document_loss in base.yaml.
    """
    losses = []
    for a_b, M, z_b in zip(entity_logits, entity_doc_matrices, doc_labels):
        doc_logits = M.transpose(0, 1) @ a_b                 # (ND_b,)  — S̃_b = a_bᵀ M
        losses.append(F.binary_cross_entropy_with_logits(doc_logits, z_b.float()))
    return torch.stack(losses).mean()


# ===========================================================================
# Subgraph-selector regularizers (§App-I, Eq. 183-187)
# ===========================================================================

def query_subgraph_contrastive_loss(
    subgraph_reprs: torch.Tensor,   # (B, d) — h̄_π(q_i) for the batch  (Eq. 183)
    query_reprs: torch.Tensor,      # (B, d) — z_{q_i}
    temperature: float = 0.1,
) -> torch.Tensor:
    """§App-I, Eq. 184 — in-batch query-subgraph contrastive loss Ω_nce.

    Positive pair: (h̄_π(q_i), z_{q_i}); in-batch negatives: (h̄_π(q_i), z_{q_j}), j≠i.
    Similarity is cosine (ℓ2-normalised inner product), per §App-I.
    """
    h = F.normalize(subgraph_reprs, dim=-1)                  # (B, d)
    z = F.normalize(query_reprs, dim=-1)                     # (B, d)
    sim = (h @ z.transpose(0, 1)) / temperature              # (B, B)  — sim/T_n
    targets = torch.arange(h.shape[0], device=h.device)      # positive = diagonal
    return F.cross_entropy(sim, targets)                     # InfoNCE form of Eq. 184


def size_regularizer(selection_probs: torch.Tensor) -> torch.Tensor:
    """§App-I, Eq. 185 — Ω_size = (1/|V|) Σ_e π_e(q). Penalises large subgraphs."""
    return selection_probs.mean()


def connectivity_smoothing_regularizer(
    selection_probs: torch.Tensor,   # (n,) — π_e(q)
    edge_index: torch.Tensor,        # (2, E)
) -> torch.Tensor:
    """§App-I, Eq. 186 — Ω_con = (1/|E|) Σ_{(u,v)∈E} (π_u − π_v)².

    Laplacian smoothing of the selection signal — neighbouring nodes should have
    similar selection probabilities (Eq. 187: Ω_con ∝ π(q)ᵀ L π(q)).
    """
    if edge_index.shape[1] == 0:
        return selection_probs.new_zeros(())
    src, dst = edge_index[0], edge_index[1]
    return ((selection_probs[src] - selection_probs[dst]) ** 2).mean()
