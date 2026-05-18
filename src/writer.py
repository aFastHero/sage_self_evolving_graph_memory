"""
SAGE — Memory Writer (reward design, MDP environment, policy interface)

Paper: https://arxiv.org/abs/2605.12061
Implements: the writer's reader-aware reward functions, its multi-turn graph-
construction MDP, and the (external) GRPO policy interface.

Section references:
  §4.1      — reader-aware writing reward                       (r_ded, r_rec, r_pre, r_ans)
  §App-O.1  — multi-turn graph-construction MDP                 (Eq. 245-251)
  §App-O.2  — frozen-GFM retrieval environment                  (Eq. 252-254)

SCOPE NOTE. The writer *policy* is an LLM and the optimiser is VeRL multi-turn
GRPO (§App-O.1) — both external. This file implements the parts that ARE fully
specified: the reward functions, the MDP transition, triple cleaning, and the
text-graph construction. The LLM and the GRPO trainer are documented stubs.
"""

from __future__ import annotations

import json
import os
import re
from abc import ABC, abstractmethod
from collections import Counter
from dataclasses import dataclass
from typing import Optional

from src.data import GraphMemory


# ===========================================================================
# External LLM interface (writer policy, judge, answerer) — §App-R
# ===========================================================================

class LLMClient(ABC):
    """Abstract LLM interface. §App-R uses GPT-4o-mini for the base LLM.

    paper2code does NOT call any real API. Provide a concrete subclass (or the
    EchoLLMClient below) to run the pipeline. Three roles use an LLM:
      - the writer policy π_θ (graph-construction actions)   — §4.1
      - the Judge in r_ded                                   — §4.1
      - the answerer LLM ŷ = LLM(q, P_k) in r_ans            — §4.1
    """

    @abstractmethod
    def generate(self, prompt: str, **kwargs) -> str:
        """Return the model completion for `prompt`."""
        raise NotImplementedError


class EchoLLMClient(LLMClient):
    """A deterministic offline stand-in so the pipeline runs without an API key.

    It is NOT a model — it returns a fixed, schema-valid response. Replace it with
    a real GPT-4o-mini-backed client for any actual experiment.
    """

    def __init__(self, canned_response: str = "{}"):
        self.canned_response = canned_response

    def generate(self, prompt: str, **kwargs) -> str:
        return self.canned_response


class OpenAILLMClient(LLMClient):
    """A concrete `LLMClient` for any OpenAI-compatible chat endpoint.

    Works with the hosted OpenAI API *and* — with no code changes — with LOCAL
    model servers (Ollama, LM Studio, llama.cpp, vLLM), which all expose the
    OpenAI chat-completions API. SAGE's base LLM is GPT-4o-mini (§App-R); a
    capable local model serves just as well. Used for all three LLM roles — the
    writer policy π_θ, the `r_ded` judge, and the `r_ans` answerer.

    Configuration is read from the environment (see `.env.example`; `src/__init__`
    loads `.env` automatically via `python-dotenv`):
      SAGE_LLM_MODEL   — model name (default: gpt-4o-mini)
      OPENAI_BASE_URL  — endpoint URL; point this at a local server for local
                         models, e.g. http://localhost:11434/v1 for Ollama
      OPENAI_API_KEY   — required ONLY for the hosted OpenAI API. When
                         OPENAI_BASE_URL points at a local server, no key is
                         needed (a placeholder is supplied automatically).

    The `openai` package is imported lazily, so importing this module does NOT
    require `openai` to be installed — only constructing the client does.

    Note on temperature: the default is 0.0 (deterministic — right for the judge
    and answerer). For the writer policy you want stochastic rollouts, so the
    GRPO group {τ_i} is diverse (Algorithm 1, line 4): construct a separate
    `OpenAILLMClient(temperature=0.7)` for `WriterPolicy`, or pass `temperature=`
    through `generate(...)`. The paper does not specify a value — [UNSPEC].
    """

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,            # [UNSPEC] — paper states no value
    ):
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise ImportError(
                "OpenAILLMClient requires the `openai` package. "
                "Install it with: pip install openai"
            ) from exc

        # Model: explicit arg > SAGE_LLM_MODEL env > gpt-4o-mini (§App-R).
        model = model or os.environ.get("SAGE_LLM_MODEL") or "gpt-4o-mini"
        # Endpoint: explicit arg > OPENAI_BASE_URL env. A non-empty base_url
        # means a local / self-hosted OpenAI-compatible server.
        base_url = base_url or os.environ.get("OPENAI_BASE_URL") or None
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            if base_url:
                # Local servers ignore the key, but the OpenAI SDK still needs
                # a non-empty string — supply a harmless placeholder.
                api_key = "local-no-key-required"
            else:
                raise ValueError(
                    "No LLM endpoint configured. For the hosted OpenAI API set "
                    "OPENAI_API_KEY; for a LOCAL model set OPENAI_BASE_URL "
                    "(e.g. http://localhost:11434/v1 for Ollama) — then no key "
                    "is needed. See .env.example."
                )

        self.model = model
        self.temperature = temperature
        self._client = OpenAI(api_key=api_key, base_url=base_url)

    def generate(self, prompt: str, **kwargs) -> str:
        """Return the model completion for `prompt` via the chat-completions API.

        A per-call `temperature` keyword overrides the constructor default. Other
        keyword arguments are accepted for `LLMClient` interface parity but are
        not forwarded — subclass if you need to pass more to the OpenAI API.

        Args are passed to `create()` explicitly rather than via `**dict`: the
        SDK's `create` is heavily overloaded and a dict-unpack defeats overload
        resolution in static type checkers.
        """
        temperature = kwargs.get("temperature", self.temperature)
        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
        )
        return (response.choices[0].message.content or "").strip()


def make_llm_client(canned_response: str = "{}", **openai_kwargs) -> LLMClient:
    """Return the LLMClient selected by the `SAGE_LLM_LIVE` environment variable.

    This is the SINGLE switch between the offline stub and real, BILLED API calls:

        SAGE_LLM_LIVE = "0"  (or unset — the default)  ->  EchoLLMClient
            Offline stub. Makes NO network calls. Free.
        SAGE_LLM_LIVE = "1"                            ->  OpenAILLMClient
            Real GPT-4o-mini chat calls (§App-R). BILLED by OpenAI. Requires
            OPENAI_API_KEY (see `.env.example` / `.env`).

    Set the variable in your `.env` file (loaded automatically by `src/__init__`).
    Because the default is the stub, nothing in this repository ever calls a paid
    API unless you deliberately set SAGE_LLM_LIVE=1.

    Args:
        canned_response: response used by EchoLLMClient in stub mode.
        openai_kwargs:    forwarded to OpenAILLMClient in live mode
                          (model, api_key, base_url, temperature).
    """
    flag = os.environ.get("SAGE_LLM_LIVE", "0").strip().lower()
    live = flag in ("1", "true", "live", "on", "yes")
    if live:
        return OpenAILLMClient(**openai_kwargs)
    return EchoLLMClient(canned_response)


# ===========================================================================
# Reward design — §4.1
# ===========================================================================

def recall_reward(evidence_docs: set, gold_docs: set) -> float:
    """§4.1 — r_rec(q, D⁺, G) = |P_k(q,G) ∩ D⁺| / |D⁺|.

    "r_rec encourages the coverage of necessary evidence" (§4.1).
    """
    if not gold_docs:
        return 0.0
    return len(evidence_docs & gold_docs) / len(gold_docs)


def precision_reward(evidence_docs: set, gold_docs: set) -> float:
    """§4.1 — r_pre(q, D⁺, G) = |P_k(q,G) ∩ D⁺| / |P_k(q,G)|.

    "r_pre penalizes the expansion of irrelevant evidence" (§4.1).
    """
    if not evidence_docs:
        return 0.0
    return len(evidence_docs & gold_docs) / len(evidence_docs)


def deducible_reward(
    query: str,
    answer: str,
    evidence_docs: list[str],
    judge_llm: LLMClient,
) -> float:
    """§4.1 — r_ded(q, y, G) = I[ Judge(q, y | P_k(q,G)) = Yes ].

    "measures whether the graph is sufficient as a knowledge carrier to support
     the derivation of the answer" (§4.1).

    [PARTIAL] §4.1 names the Judge but gives no prompt. We use a minimal yes/no
    judge prompt; swap in the authors' prompt if it is released.
    """
    evidence_block = "\n".join(f"- {d}" for d in evidence_docs)
    prompt = (
        "You are a strict judge. Given the evidence below, can the answer to the "
        "question be correctly derived? Reply with exactly 'Yes' or 'No'.\n\n"
        f"Question: {query}\nAnswer: {answer}\nEvidence:\n{evidence_block}\n\nVerdict:"
    )
    verdict = judge_llm.generate(prompt).strip().lower()
    return 1.0 if verdict.startswith("yes") else 0.0


def token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 between two strings (the standard SQuAD-style metric).

    Used by r_ans (§4.1) and by evaluate.py for end-to-end QA F1 (§App-R).
    """
    pred_tokens = prediction.lower().split()
    ref_tokens = reference.lower().split()
    if not pred_tokens or not ref_tokens:
        return float(pred_tokens == ref_tokens)
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def answer_reward(
    query: str,
    answer_aliases: list[str],
    evidence_docs: list[str],
    answerer_llm: LLMClient,
) -> float:
    """§4.1 — r_ans(q, y, G) = max_{y'∈Y(y)} F1(ŷ, y'),  ŷ = LLM(q, P_k(q,G)).

    "an answer-level auxiliary reward ... where Y(y) is the set of answer aliases"
     (§4.1).
    """
    evidence_block = "\n".join(f"- {d}" for d in evidence_docs)
    prompt = (
        f"Answer the question using only the evidence.\n\nQuestion: {query}\n"
        f"Evidence:\n{evidence_block}\n\nAnswer:"
    )
    prediction = answerer_llm.generate(prompt).strip()
    return max((token_f1(prediction, alias) for alias in answer_aliases), default=0.0)


def hybrid_task_reward(
    r_rec: float, r_pre: float, r_ded: float,
    alpha: float = 1.0, beta: float = 1.0, gamma: float = 1.0,
) -> float:
    """§4.1 — r_task = (α·r_rec + β·r_pre + γ·r_ded) / (α + β + γ).

    "we adopt a hybrid task reward" — mitigates the bias of any single reward (§4.1).
    """
    return (alpha * r_rec + beta * r_pre + gamma * r_ded) / (alpha + beta + gamma)


def repetition_rate(triples: list[tuple]) -> float:
    """§4.1 — ρ_rep(G) = (|T(G)| − |uniq(T(G))|) / |T(G)|.

    "to prevent the policy from inflating the graph size by stacking duplicate
     triples" (§4.1). T(G) is the multiset of written triples.
    """
    if not triples:
        return 0.0
    total = len(triples)
    unique = len(set(triples))
    return (total - unique) / total


def trajectory_return(
    r_task: float,
    repetition: float,
    format_rewards: list[float],
    lambda_repetition: float = 0.5,
    lambda_format: float = 0.1,
) -> float:
    """§4.1 — R(τ) = r_task(τ) − λ_rep·ρ_rep(G_τ) + λ_fmt·Σ_t r_fmt_t.

    The trajectory-level return that the writer's GRPO optimiser maximises.
    """
    return r_task - lambda_repetition * repetition + lambda_format * sum(format_rewards)


# ===========================================================================
# Multi-turn graph-construction MDP — §App-O.1
# ===========================================================================

# §App-O.1 — ζ_t interaction control flag values.
STAGE_CONSTRUCT = "construct"   # still building the graph
STAGE_RAG = "rag"               # switched to the reading stage
STAGE_STOP = "stop"             # terminated (illegal action)


@dataclass
class WriterState:
    """§App-O.1, Eq. 246 — s_t = (q, G_t, D^proc_t, D^rem_t, ζ_t)."""
    query: str
    triples: list[tuple]                       # accumulated (subj, rel, obj) triples
    triple_sources: list[int]                  # document index each triple came from
    processed_docs: list[int]                  # D^proc_t
    remaining_docs: list[int]                  # D^rem_t
    stage: str = STAGE_CONSTRUCT               # ζ_t


def clean_triples(raw: str) -> Optional[list[tuple]]:
    """§App-O.1 — parse + strictly clean a triple action.

    "the environment first checks whether the action can be parsed by json_repair,
     and strictly cleans the triples: items with missing keys, empty strings, or
     non-dictionary entries are all removed."

    Returns the cleaned triple list, or None if the JSON is unparseable (which
    §App-O.1 treats as an illegal action → immediate termination, zero reward).
    """
    parsed = _json_repair(raw)
    if not isinstance(parsed, list):
        return None
    cleaned: list[tuple] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue                                  # non-dictionary entry — drop
        s = item.get("subject")
        r = item.get("relation")
        o = item.get("object")
        if not (isinstance(s, str) and isinstance(r, str) and isinstance(o, str)):
            continue                                  # missing key / non-string — drop
        if not (s.strip() and r.strip() and o.strip()):
            continue                                  # empty string — drop
        cleaned.append((s.strip(), r.strip(), o.strip()))
    return cleaned


def _json_repair(raw: str) -> object:
    """Minimal stand-in for the `json_repair` library named in §App-O.1.

    Tries a direct parse, then extracts the first JSON array/object substring.
    A production deployment should use the actual `json_repair` package.
    """
    try:
        return json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        pass
    match = re.search(r"(\[.*\]|\{.*\})", raw or "", re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return None
    return None


class WriterMDPEnv:
    """§App-O.1 — the finite-horizon MDP M = (S, A, P, R, ρ_0, H) (Eq. 245).

    Drives the writer through multi-turn graph construction. By default it uses
    the iterative protocol (§App-O.1: "We adopt the iterative strategy by
    default"): documents are read one per turn and triples are attributed to the
    current document, giving explicit source edges (Eq. 251).
    """

    def __init__(self, iterative: bool = True, max_turns: int = 20):
        self.iterative = iterative          # §App-O.1 — iterative vs non-iterative
        self.max_turns = max_turns          # H — finite horizon

    def reset(self, query: str, documents: list[str]) -> WriterState:
        """ρ_0 — initial state: empty graph, all documents remaining."""
        return WriterState(
            query=query,
            triples=[],
            triple_sources=[],
            processed_docs=[],
            remaining_docs=list(range(len(documents))),
            stage=STAGE_CONSTRUCT,
        )

    def step(self, state: WriterState, raw_action: str) -> WriterState:
        """§App-O.1, Eq. 248 — environment transition P(s_t, a_t).

        - legal triple action  -> append triples, advance one document
        - illegal JSON         -> stage = STOP, zero reward
        - no documents left    -> stage = RAG (switch to the reading stage)
        """
        if not state.remaining_docs:
            state.stage = STAGE_RAG
            return state

        triples = clean_triples(raw_action)
        if triples is None:
            # Illegal action — Eq. 248 third case: terminate with zero reward.
            state.stage = STAGE_STOP
            return state

        # Legal action — Eq. 248 first case: G_{t+1} = G_t ⊕ T_t.
        current_doc = state.remaining_docs[0]
        state.triples.extend(triples)
        state.triple_sources.extend([current_doc] * len(triples))
        state.processed_docs.append(current_doc)
        state.remaining_docs = state.remaining_docs[1:]
        if not state.remaining_docs:
            state.stage = STAGE_RAG          # all docs processed -> reading stage
        return state

    def build_graph_memory(
        self,
        state: WriterState,
        documents: list[str],
        entity_embed_fn=None,
        static_dim: int = 64,
    ) -> GraphMemory:
        """§App-O.1, Eq. 249-251 — construct the text-graph G = (V_e∪V_d, E_ee∪E_ed).

        Args:
            state:           the (terminal) writer state holding all triples
            documents:       the raw document texts
            entity_embed_fn: optional callable name->vector for the entity static
                             feature x_e; if None, random features are used (toy).
            static_dim:      dimension of x_e — MUST match the reader's
                             `node_static_dim` so the reader can consume the graph.

        Returns a GraphMemory consumed by the SAGEReader.
        """
        return GraphMemory.from_triples(
            triples=state.triples,
            triple_sources=state.triple_sources,
            documents=documents,
            entity_embed_fn=entity_embed_fn,
            static_dim=static_dim,
        )


# ===========================================================================
# GRPO policy interface — §4.1 / §App-O.1 (external optimiser)
# ===========================================================================

def compute_group_advantages(returns: list[float], eps: float = 1e-8) -> list[float]:
    """§4.1 — GRPO group-relative advantage: A_i = (R_i − mean(R)) / (std(R) + ε).

    GRPO replaces a learned value baseline with the mean return of the rollout
    group {τ_i}_{i=1}^G (Algorithm 1, lines 4-9). This function computes that
    baseline-subtracted, std-normalised advantage. The clipped-surrogate update
    itself needs per-token old/new log-probs from the LLM and is performed by the
    external trainer — see `WriterPolicy.update_policy`.
    """
    n = len(returns)
    if n == 0:
        return []
    mean = sum(returns) / n
    var = sum((r - mean) ** 2 for r in returns) / n
    std = var ** 0.5
    return [(r - mean) / (std + eps) for r in returns]


class WriterPolicy:
    """§4.1 / §App-O.1 — the writer policy π_θ wrapper.

    The policy is an LLM (GPT-4o-mini, §App-R) trained with VeRL's multi-turn
    clipped GRPO (§App-O.1). paper2code does not reimplement an RL-from-an-LLM
    trainer; `update_policy` is a documented stub. Rollout collection and reward
    computation — which ARE fully specified — live in this file and train.py.
    """

    def __init__(self, llm: LLMClient, clip_eps: float = 0.2):
        self.llm = llm                  # the LLM backing π_θ
        self.clip_eps = clip_eps        # §4.1 "standard clipped GRPO" — [UNSPEC] value

    def act(self, state: WriterState, prompt: str) -> str:
        """Sample an action a_t ∼ π_θ(·|s_t) (Eq. 247) — raw JSON string.

        §App-O.1 — the policy acts on the MDP state s_t. We surface the current
        construction progress (processed / remaining documents, triples so far)
        in the prompt, so the LLM policy is conditioned on s_t and not on q alone.
        """
        progress = (
            f"[state: {len(state.processed_docs)} docs processed, "
            f"{len(state.remaining_docs)} remaining, "
            f"{len(state.triples)} triples written so far]"
        )
        return self.llm.generate(f"{progress}\n{prompt}")

    def update_policy(self, rollouts: list, advantages: list[float]) -> None:
        """STUB — clipped multi-turn GRPO update of π_θ.

        Fully implementing this requires the VeRL training stack (§App-O.1:
        "training of our graph constructor is implemented through VeRL's
        multi-turn GRPO loop"): per-token log-probabilities of the LLM policy, a
        reference policy for the clipped ratio, and an optimiser over the LLM
        weights. None of that is reproducible without the LLM and VeRL.

        What IS specified and IS implemented here / in train.py:
          - the reward functions (above)
          - the trajectory return R(τ)
          - the GRPO group-relative advantage (`compute_group_advantages`)

        To complete this for a real run, integrate VeRL and apply the clipped
        surrogate  min(ρ·A, clip(ρ, 1±clip_eps)·A)  with ρ the policy ratio.
        """
        raise NotImplementedError(
            f"Writer GRPO update is out of paper2code scope: it requires the "
            f"VeRL multi-turn trainer + an LLM policy (see §App-O.1). Received "
            f"{len(rollouts)} rollout(s) and {len(advantages)} advantage(s) — "
            f"the rewards, returns and GRPO advantages ARE implemented; only the "
            f"LLM-weight update step is external."
        )
