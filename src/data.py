"""
SAGE — Data structures & dataset skeleton

Paper: https://arxiv.org/abs/2605.12061
Implements: the heterogeneous text-graph memory `GraphMemory` (the object the
writer produces and the reader consumes) and a dataset skeleton for the knowledge-
intensive memory samples x = (q, D, D⁺, y).

Section references:
  §3        — memory sample x = (q, D, D⁺, y)
  §App-O.1  — text-graph G = (V_e∪V_d, E_ee∪E_ed)   (Eq. 249-251)
  §App-O.2  — sparse entity-document matrix M, IDF weights
  §App-R    — datasets (NQ, PopQA, HotpotQA, 2Wiki, MuSiQue, AmazonQA,
              LongMemEval, HaluMem)

This file deliberately provides skeletons, not loaders: SAGE evaluates on eight
public benchmarks (§App-R) whose download/preprocessing is out of paper2code
scope. `__getitem__` documents the exact tensor contract instead.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

import torch
from torch.utils.data import Dataset


# ---------------------------------------------------------------------------
# The heterogeneous graph memory — §App-O.1, Eq. 249-251
# ---------------------------------------------------------------------------

@dataclass
class GraphMemory:
    """§App-O.1, Eq. 249 — text-graph memory G = (V_e ∪ V_d, E_ee ∪ E_ed).

    Fields:
      entity_names       — V_e, the entity node vocabulary (subjects/objects)
      entity_edge_index  — E_ee as a (2, E) long tensor (entity-entity edges)
      relation_names     — the relation r of each entity-entity edge
      documents          — V_d, the raw document texts
      entity_doc_matrix  — M ∈ {0,1}^{n×ND}, the E_ed source-edge incidence (Eq. 251)
      node_static_features — x_e, the "solidified long-term memory" of each entity (§4.2)
    """
    entity_names: list[str]
    entity_edge_index: torch.Tensor          # (2, E) long
    relation_names: list[str]
    documents: list[str]
    entity_doc_matrix: torch.Tensor          # (n, ND) float {0,1}
    node_static_features: torch.Tensor       # (n, d_x) float

    @property
    def num_entities(self) -> int:
        return len(self.entity_names)

    @property
    def num_documents(self) -> int:
        return len(self.documents)

    @classmethod
    def from_triples(
        cls,
        triples: list[tuple],            # list of (subject, relation, object)
        triple_sources: list[int],       # document index each triple came from
        documents: list[str],
        entity_embed_fn: Optional[Callable[[str], torch.Tensor]] = None,
        static_dim: int = 64,
    ) -> "GraphMemory":
        """§App-O.1, Eq. 249-251 — build the text-graph from the writer's triples.

        E_ee = {(u, r, v)} from the triples (Eq. 250); E_ed = source edges linking
        every triple's endpoints to the document it came from (Eq. 251).

        Args:
            entity_embed_fn: name -> static feature x_e (an external text encoder).
                             If None, random features are used (toy / smoke-test).
        """
        # V_e — deduplicate entity strings from triple subjects and objects.
        name_to_idx: dict[str, int] = {}
        for s, _r, o in triples:
            for name in (s, o):
                if name not in name_to_idx:
                    name_to_idx[name] = len(name_to_idx)
        entity_names = list(name_to_idx.keys())
        n = len(entity_names)
        nd = len(documents)

        # E_ee — entity-entity edges (Eq. 250).
        src, dst, rels = [], [], []
        doc_matrix = torch.zeros(n, max(nd, 1))
        for (s, r, o), doc in zip(triples, triple_sources):
            si, oi = name_to_idx[s], name_to_idx[o]
            src.append(si)
            dst.append(oi)
            rels.append(r)
            # E_ed — Eq. 251: both endpoints get a source edge to their document.
            if 0 <= doc < nd:
                doc_matrix[si, doc] = 1.0
                doc_matrix[oi, doc] = 1.0
        edge_index = (
            torch.tensor([src, dst], dtype=torch.long)
            if src else torch.zeros(2, 0, dtype=torch.long)
        )

        # x_e — static entity features ("solidified long-term memory", §4.2).
        if entity_embed_fn is not None:
            static = torch.stack([entity_embed_fn(name) for name in entity_names]) \
                if n else torch.zeros(0, static_dim)
        else:
            # [UNSPEC] x_e source not pinned by the paper — random for smoke tests.
            static = torch.randn(n, static_dim)

        return cls(
            entity_names=entity_names,
            entity_edge_index=edge_index,
            relation_names=rels,
            documents=documents,
            entity_doc_matrix=doc_matrix,
            node_static_features=static,
        )


def compute_idf_weights(entity_doc_matrix: torch.Tensor) -> torch.Tensor:
    """§App-O.2 — IDF weights w_idf "defined according to the document frequency".

    [UNSPEC] §App-O.2 names IDF weighting but gives no formula. We use the standard
    smoothed IDF  w_idf(e) = log(ND / (1 + f(e))) + 1,  f(e) = document frequency.

    Returns: w_idf — shape: (n,)
    """
    nd = entity_doc_matrix.shape[1]
    doc_freq = entity_doc_matrix.sum(dim=1)                  # f(e), shape (n,)
    return torch.log(nd / (1.0 + doc_freq)) + 1.0


# ---------------------------------------------------------------------------
# Training sample — §3
# ---------------------------------------------------------------------------

@dataclass
class HeteroGraphMemorySample:
    """§3 — a knowledge-intensive memory sample x = (q, D, D⁺, y).

    Fields:
      query                  — q
      documents              — D, the candidate historical memory fragments {d_i}
      gold_doc_indices       — D⁺ ⊆ D, indices of the gold evidence documents
      answer                 — y, the ground-truth answer
      answer_aliases         — Y(y), the alias set used by r_ans (§4.1)
      supporting_entity_names — entities that should be activated (for SFT labels;
                                §App-N entity-level supervision y_{b,e})
    """
    query: str
    documents: list[str]
    gold_doc_indices: set
    answer: str
    answer_aliases: list[str] = field(default_factory=list)
    supporting_entity_names: list[str] = field(default_factory=list)

    def entity_labels(self, graph: GraphMemory) -> torch.Tensor:
        """§App-N.1 — derive the supporting-entity mask y_{b,e} ∈ {0,1} for `graph`."""
        support = set(self.supporting_entity_names)
        return torch.tensor(
            [1.0 if name in support else 0.0 for name in graph.entity_names]
        )

    def doc_labels(self, graph: GraphMemory) -> torch.Tensor:
        """§App-N.3 — supporting-document mask z_{b,i} ∈ {0,1} for `graph`."""
        return torch.tensor(
            [1.0 if i in self.gold_doc_indices else 0.0
             for i in range(graph.num_documents)]
        )


# ---------------------------------------------------------------------------
# Dataset skeleton — §App-R
# ---------------------------------------------------------------------------

class SAGEMemoryDataset(Dataset):
    """Skeleton dataset of HeteroGraphMemorySample items.

    SAGE evaluates on eight public benchmarks (§App-R): NQ, PopQA, HotpotQA,
    2WikiMultiHopQA, MuSiQue, AmazonQA, LongMemEval, HaluMem. Their download and
    preprocessing are out of paper2code scope (see REPRODUCTION_NOTES.md).

    TO USE THIS CLASS, implement `_load_samples` for your dataset. Each item must
    be a HeteroGraphMemorySample. The writer's MDP (writer.py) turns (q, D) into a
    GraphMemory; the reader (model.py) then consumes that graph.
    """

    def __init__(self, data_root: str, split: str = "train"):
        self.data_root = data_root
        self.split = split
        # TODO(user): populate via `_load_samples`. Left empty so imports succeed.
        self.samples: list[HeteroGraphMemorySample] = self._load_samples()

    def _load_samples(self) -> list[HeteroGraphMemorySample]:
        """TODO(user): parse the benchmark files under `self.data_root`.

        Expected per-record fields (names vary by benchmark):
          - question text                       -> query
          - candidate passages / memory chunks  -> documents
          - gold/supporting passage ids         -> gold_doc_indices
          - answer (+ aliases if available)     -> answer / answer_aliases
          - supporting entities (if annotated)  -> supporting_entity_names

        Returns an empty list by default — replace with real parsing.
        """
        return []

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> HeteroGraphMemorySample:
        return self.samples[idx]


def make_toy_sample(seed: int = 0) -> HeteroGraphMemorySample:
    """A tiny in-memory sample so the pipeline / notebook run with no data download.

    Not from the paper — a fixture mirroring the §3 sample contract. The graph is a
    multi-hop chain (q anchors on 'cornu ammonis', answer entity is 'sage').
    """
    documents = [
        "Cornu Ammonis is another name for the hippocampus.",   # doc 0
        "HippoRAG is a memory method inspired by the hippocampus.",  # doc 1
        "GraphRAG organizes documents and entities as a graph.",      # doc 2
        "SAGE builds on GraphRAG for self-evolving graph memory.",    # doc 3
        "An unrelated note about USB ports and laptop batteries.",    # doc 4 distractor
    ]
    return HeteroGraphMemorySample(
        query="Which graph-memory work builds on the hippocampus-inspired line?",
        documents=documents,
        gold_doc_indices={0, 1, 2, 3},
        answer="SAGE",
        answer_aliases=["SAGE", "Self-evolving Agentic Graph-memory Engine"],
        supporting_entity_names=["cornu ammonis", "hippocampus", "hipporag",
                                 "graphrag", "sage"],
    )
