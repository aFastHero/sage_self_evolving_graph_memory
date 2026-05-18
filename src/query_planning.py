"""
SAGE — Cognition-inspired Structured Query Planning

Paper: https://arxiv.org/abs/2605.12061
Implements: the two-stage query planner P_ω(q) that turns a natural-language query
into structured retrieval signals for the reader's soft addressing.

Section references:
  §4.2      — "Cognition-inspired Structured Query Planning"
  §App-K.1  — notation of the planning tuple
  §App-K.2  — two-stage Extractor / Inferer planner   (Eq. 212, Figures 6 & 7)

The planner calls an LLM (the prompt templates below are reproduced verbatim from
Figures 6 & 7). It does not score entities itself — its output feeds the six soft-
addressing cues in model.py (Eq. 1).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import torch

from src.writer import LLMClient, _json_repair


# ---------------------------------------------------------------------------
# Planning output — §App-K.1, Eq. 212
# ---------------------------------------------------------------------------

@dataclass
class QueryPlan:
    """§4.2 / §App-K.1 — P_ω(q) = (E_exp, A, C_rel, C_hard, τ, {(q̃_m, α_m, t_m)}).

    Field-by-field (§App-K.1):
      explicit_entities (E_exp) — "a direct anchor for memory (explicit entities)"
      aliases           (A)     — "the brain's multiple representational habits"
      relation_clues    (C_rel) — "the relational network in semantic memory"
      hard_constraints  (C_hard)— "spatiotemporal and logical boundaries"
      answer_type       (τ)     — "the cognitive template of the target memory"
      pseudo_queries    (q̃_m)  — "multiple exploratory recalls (Simulated Recall)"
      confidences       (α_m)   — per-pseudo-query confidence

    NOTE: §4.2 notation also lists per-pseudo-query intents t_m, but the actual
    Inferer schema (Fig. 7) returns only `pseudo_queries` + `rewriter_confidence`.
    We expose t_m as an (empty by default) field. See REPRODUCTION_NOTES.md.
    """
    explicit_entities: list[str] = field(default_factory=list)
    aliases: dict[str, list[str]] = field(default_factory=dict)
    relation_clues: list[str] = field(default_factory=list)
    hard_constraints: dict = field(default_factory=dict)
    answer_type: str = ""
    pseudo_queries: list[str] = field(default_factory=list)
    confidences: list[float] = field(default_factory=list)
    intents: list[str] = field(default_factory=list)  # t_m — not in Fig. 7 schema


# ---------------------------------------------------------------------------
# Prompt templates — reproduced verbatim from §App-K.2 (Figures 6 & 7)
# ---------------------------------------------------------------------------

# §App-K.2, Figure 6 — Extractor prompt template (verbatim).
EXTRACTOR_PROMPT = """You are a retrieval planner for graph-based multi-hop QA.
Question:
{QUESTION}
Extract structured retrieval signals.
Return JSON only with keys:
{{
"explicit_entities": [string],
"candidate_aliases": {{"entity": [alias]}},
"relation_clues": [string],
"constraints": {{}},
"answer_type": "string"
}}
Rules: keep entries short, avoid explanations, keep empty fields as [] or {{}}."""

# §App-K.2, Figure 7 — Inferer prompt template (verbatim).
INFERER_PROMPT = """You are a retrieval planner for graph-based multi-hop QA.
Question:
{QUESTION}
Structured extraction:
{EXTRACTOR_JSON}
Generate at most {M} retrieval intents that help locate:
- evidence directly supporting the target relation;
- bridge entities required for multi-hop reasoning;
- documents likely to contain the target attribute;
- evidence satisfying temporal, spatial, type, comparison or negation constraints;
- evidence using aliases or alternative mentions.
Return JSON only with keys:
{{
"pseudo_queries": [string],
"rewriter_confidence": [number]
}}"""


# ---------------------------------------------------------------------------
# Two-stage planner — §App-K.2
# ---------------------------------------------------------------------------

class QueryPlanner:
    """§App-K.2 — two-stage planner: Extractor (Fig. 6) then Inferer (Fig. 7).

    "It consists of two stages: Extractor extracts explicit entities, aliases,
     relation clues, hard constraints, and the answer type; Inferer generates at
     most M retrieval intents based on the extraction results." (§App-K.2)
    """

    def __init__(self, llm: LLMClient, num_pseudo_queries: int = 4):
        self.llm = llm
        # M — "at most M retrieval intents" (§App-K.2). [UNSPEC] value.
        self.num_pseudo_queries = num_pseudo_queries

    def plan(self, query: str) -> QueryPlan:
        """Run both planning stages and return the structured QueryPlan."""
        extraction = self._run_extractor(query)
        pseudo = self._run_inferer(query, extraction)
        return QueryPlan(
            explicit_entities=extraction.get("explicit_entities", []) or [],
            aliases=extraction.get("candidate_aliases", {}) or {},
            relation_clues=extraction.get("relation_clues", []) or [],
            hard_constraints=extraction.get("constraints", {}) or {},
            answer_type=extraction.get("answer_type", "") or "",
            pseudo_queries=pseudo.get("pseudo_queries", []) or [],
            confidences=pseudo.get("rewriter_confidence", []) or [],
        )

    def _run_extractor(self, query: str) -> dict:
        """Stage 1 — Extractor (Fig. 6). Returns the parsed extraction dict."""
        prompt = EXTRACTOR_PROMPT.format(QUESTION=query)
        raw = self.llm.generate(prompt)
        parsed = _json_repair(raw)
        return parsed if isinstance(parsed, dict) else {}

    def _run_inferer(self, query: str, extraction: dict) -> dict:
        """Stage 2 — Inferer (Fig. 7). Returns the parsed pseudo-query dict."""
        prompt = INFERER_PROMPT.format(
            QUESTION=query,
            EXTRACTOR_JSON=json.dumps(extraction, ensure_ascii=False),
            M=self.num_pseudo_queries,
        )
        raw = self.llm.generate(prompt)
        parsed = _json_repair(raw)
        if not isinstance(parsed, dict):
            return {}
        # §App-K.2 — "Generate at most M retrieval intents": enforce the cap.
        pq = (parsed.get("pseudo_queries") or [])[: self.num_pseudo_queries]
        conf = (parsed.get("rewriter_confidence") or [])[: self.num_pseudo_queries]
        return {"pseudo_queries": pq, "rewriter_confidence": conf}


# ---------------------------------------------------------------------------
# Bridge: QueryPlan -> the six soft-addressing cues of Eq. 1
# ---------------------------------------------------------------------------

def build_addressing_signals(
    plan: QueryPlan,
    entity_names: list[str],
    embed_fn=None,
) -> torch.Tensor:
    """§4.2, Eq. 1 — assemble the (n, 6) per-entity cue tensor for SoftAddressing.

    The six columns correspond, in order, to the six terms of Eq. 1:
      0  Exact(e, E_exp)              — explicit-entity match
      1  Alias(e, A)                  — alias match
      2  max_m cos(Emb(desc(e)), Emb(q̃_m)) — pseudo-query similarity
      3  Type(e, τ)                   — answer-type match
      4  Cons(e, C_hard)              — hard-constraint consistency
      5  Σ_ξ∈NER(q) EL(e|ξ)           — entity-linking score

    [PARTIAL / SCOPE] Eq. 1 specifies the *combination* of these cues; computing
    each cue faithfully needs an NER model, an entity-linking model and a text
    encoder (§4.2) — all out of paper2code scope. This function provides a
    transparent LEXICAL reference: exact/alias/type/constraint matching by string
    containment, and (if `embed_fn` is given) real cosine similarity for column 2;
    otherwise column 2 falls back to token-overlap. Replace with model-based cues
    for any real experiment. See REPRODUCTION_NOTES.md.
    """
    n = len(entity_names)
    signals = torch.zeros(n, 6)
    explicit = {e.lower() for e in plan.explicit_entities}
    alias_set = {a.lower() for v in plan.aliases.values() for a in v}
    answer_type = plan.answer_type.lower()
    constraint_tokens = _flatten_tokens(plan.hard_constraints)

    for i, name in enumerate(entity_names):
        nm = name.lower()
        signals[i, 0] = 1.0 if nm in explicit else 0.0                 # Exact
        signals[i, 1] = 1.0 if nm in alias_set else 0.0                # Alias
        signals[i, 2] = _pseudo_query_similarity(nm, plan.pseudo_queries, embed_fn)
        signals[i, 3] = 1.0 if answer_type and answer_type in nm else 0.0  # Type
        signals[i, 4] = float(any(t in nm for t in constraint_tokens))     # Cons
        signals[i, 5] = 1.0 if nm in explicit else 0.0                 # EL (lexical)
    return signals


def _flatten_tokens(obj) -> list[str]:
    """Collect lowercase string tokens from a (possibly nested) constraints dict."""
    tokens: list[str] = []
    if isinstance(obj, dict):
        for v in obj.values():
            tokens.extend(_flatten_tokens(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            tokens.extend(_flatten_tokens(v))
    elif isinstance(obj, str) and obj.strip():
        tokens.append(obj.lower())
    return tokens


def _pseudo_query_similarity(name: str, pseudo_queries: list[str], embed_fn) -> float:
    """Column 2 of Eq. 1 — max_m cos(Emb(desc(e)), Emb(q̃_m)).

    Uses real cosine if `embed_fn` is supplied; otherwise token-overlap fallback.
    """
    if not pseudo_queries:
        return 0.0
    if embed_fn is not None:
        e = torch.nn.functional.normalize(embed_fn(name), dim=0)
        sims = [
            float(e @ torch.nn.functional.normalize(embed_fn(q), dim=0))
            for q in pseudo_queries
        ]
        return max(sims)
    name_tokens = set(name.split())
    overlaps = [
        len(name_tokens & set(q.lower().split())) / max(len(name_tokens), 1)
        for q in pseudo_queries
    ]
    return max(overlaps)
