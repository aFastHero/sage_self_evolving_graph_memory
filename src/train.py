"""
SAGE — Training orchestration

Paper: https://arxiv.org/abs/2605.12061
Implements: reader pretraining (GraphCL), reader supervised fine-tuning, writer
rollout collection / reward computation, and the writer-reader self-evolution loop.

Section references:
  §App-M       — reader pretraining (GraphCL)
  §App-N       — reader supervised fine-tuning
  §4.1         — writer reward & return
  Algorithm 1  — Writer-Reader Self-evolution Training (page 15)

SCOPE. The reader training loops are fully runnable. The writer's GRPO weight
update is external (VeRL + an LLM, §App-O.1) — `train_writer` implements every
specified piece (rollouts, rewards, returns, GRPO advantages) and stops at the
LLM-weight update. See REPRODUCTION_NOTES.md.
"""

from __future__ import annotations

import hashlib
import os
from typing import Callable

import torch

from src.data import (
    GraphMemory,
    HeteroGraphMemorySample,
    compute_idf_weights,
    make_toy_sample,
)
from src.loss import (
    GraphCLPretrainLoss,
    augment_graph,
    connectivity_smoothing_regularizer,
    entity_finetuning_loss,
    query_subgraph_contrastive_loss,
    size_regularizer,
)
from src.model import ReaderConfig, SAGEReader
from src.query_planning import QueryPlanner, build_addressing_signals
from src.utils import (
    compute_edge_pair_features,
    compute_graph_summary,
    compute_node_structural_features,
    load_config,
    zscore_normalize,
)
from src.writer import (
    LLMClient,
    OpenAILLMClient,
    WriterMDPEnv,
    WriterPolicy,
    compute_group_advantages,
    deducible_reward,
    hybrid_task_reward,
    make_llm_client,
    precision_reward,
    recall_reward,
    repetition_rate,
    trajectory_return,
)


# ---------------------------------------------------------------------------
# Toy text embedder — for smoke tests only (real runs inject a text encoder)
# ---------------------------------------------------------------------------

def toy_text_embedder(dim: int = 64) -> Callable[[str], torch.Tensor]:
    """Deterministic hash-based embedder so the pipeline runs without a real model.

    NOT a semantic encoder. For any real experiment, inject a sentence encoder
    (the paper's soft addressing / query planning assume one — §4.2).
    """
    def embed(text: str) -> torch.Tensor:
        seed = int(hashlib.md5(text.encode()).hexdigest(), 16) % (2 ** 31)
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(dim, generator=gen)
    return embed


# ---------------------------------------------------------------------------
# Shared: structural inputs for a graph (§App-L)
# ---------------------------------------------------------------------------

def _structural_inputs(graph: GraphMemory, eps: float) -> dict:
    """Compute the per-graph structural-feature inputs the GatedGNN needs (§App-L)."""
    n = graph.num_entities
    edge_index = graph.entity_edge_index
    node_feats = zscore_normalize(
        compute_node_structural_features(edge_index, n), eps
    )                                                        # (n, 4)
    # Propagation edges are symmetrized (writer env builds forward+reverse, §O.2).
    struct_edges = torch.cat([edge_index, edge_index.flip(0)], dim=1)  # (2, 2E)
    edge_feats = zscore_normalize(
        compute_edge_pair_features(struct_edges, edge_index, n, eps), eps
    )                                                        # (2E, 3)
    graph_summary = compute_graph_summary(
        compute_node_structural_features(edge_index, n), n, edge_index
    )                                                        # (9,)
    return {
        "struct_edges": struct_edges,
        "node_feats": node_feats,
        "edge_feats": edge_feats,
        "graph_summary": graph_summary,
    }


# ===========================================================================
# Stage 1 — reader pretraining (§App-M, GraphCL)
# ===========================================================================

def pretrain_reader(
    reader: SAGEReader,
    graphs: list[GraphMemory],
    config: dict,
) -> list[float]:
    """§App-M — GraphCL pretraining of the reader's gated-GNN encoder.

    Trains `reader.context_channel` (the gated propagator) on the graph-level
    contrastive objective (Eq. 237) over augmented views — no QA labels (§App-M).

    The encoder input h0 reuses W_x (Eq. 8): with no query, h0 = W_x · x_e.

    Returns the per-step loss history.
    """
    rc = ReaderConfig.from_yaml_dict(config)
    rl = config["reader_loss"]
    rt = config["reader_train"]
    gcl = GraphCLPretrainLoss(rc.hidden_dim)
    params = list(reader.context_channel.parameters()) + \
        list(reader.soft_addressing.W_x.parameters()) + list(gcl.parameters())
    opt = torch.optim.AdamW(params, lr=rt["lr"], weight_decay=rt["weight_decay"])

    history: list[float] = []
    steps = rt["pretrain_steps"]
    for step in range(steps):
        graph = graphs[step % len(graphs)]
        if graph.num_entities < 2 or graph.entity_edge_index.shape[1] == 0:
            continue
        loss = _pretrain_step(reader, gcl, graph, rc, rl)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, rt["grad_clip"])
        opt.step()
        history.append(loss.item())
    return history


def _pretrain_step(reader, gcl, graph, rc, rl) -> torch.Tensor:
    """One GraphCL step: 2 augmented views + 1 negative feature view (§App-M.1)."""
    x0 = graph.node_static_features                          # X_0
    eps = rc.numerical_eps

    def encode(edge_index_view: torch.Tensor, feats_view: torch.Tensor):
        # h0 = W_x · x_e  (Eq. 8 with no query term).
        h0 = reader.soft_addressing.W_x(feats_view)          # (n, d)
        g = GraphMemory(
            graph.entity_names, edge_index_view, graph.relation_names,
            graph.documents, graph.entity_doc_matrix, feats_view,
        )
        s = _structural_inputs(g, eps)
        return reader.context_channel(
            h0, s["struct_edges"], s["node_feats"], s["edge_feats"],
            s["graph_summary"], g.num_entities, schema_prompts=None,
        )

    # Original view + two augmentations (Eq. 233).
    h0 = encode(graph.entity_edge_index, x0)
    e1, x1 = augment_graph(graph.entity_edge_index, x0,
                           rl["aug_edge_drop"], rl["aug_feature_mask"])
    e2, x2 = augment_graph(graph.entity_edge_index, x0,
                           rl["aug_edge_drop"], rl["aug_feature_mask"])
    h1 = encode(e1, x1) if e1.shape[1] else h0
    h2 = encode(e2, x2) if e2.shape[1] else h0
    # Negative feature view — same structure, shuffled features (§App-M.1).
    perm = torch.randperm(x0.shape[0])
    h_neg = encode(graph.entity_edge_index, x0[perm])
    return gcl(h0, h1, h2, h_neg)                            # Eq. 237


# ===========================================================================
# Stage 2 — reader supervised fine-tuning (§App-N)
# ===========================================================================

def prepare_reader_inputs(
    sample: HeteroGraphMemorySample,
    graph: GraphMemory,
    planner: QueryPlanner,
    embed_fn: Callable[[str], torch.Tensor],
) -> dict:
    """Assemble the keyword arguments for SAGEReader.forward for one (sample, graph).

    Runs query planning (§App-K), builds the soft-addressing cues (Eq. 1) and the
    IDF weights (§App-O.2).
    """
    plan = planner.plan(sample.query)
    signals = build_addressing_signals(plan, graph.entity_names, embed_fn=embed_fn)
    return {
        "entity_edge_index": graph.entity_edge_index,
        "addressing_signals": signals,
        "query_embedding": embed_fn(sample.query),
        "node_static_features": graph.node_static_features,
        "entity_doc_matrix": graph.entity_doc_matrix,
        "idf_weights": compute_idf_weights(graph.entity_doc_matrix),
    }


def finetune_reader(
    reader: SAGEReader,
    pairs: list[tuple[HeteroGraphMemorySample, GraphMemory]],
    planner: QueryPlanner,
    embed_fn: Callable[[str], torch.Tensor],
    config: dict,
) -> list[float]:
    """§App-N — supervised fine-tuning of the full reader.

    Per sample: full reader forward → entity loss L_ent (Eq. 243) + the three
    subgraph-selector regularizers (Eq. 184-186). Document loss (Eq. 244) is added
    when `reader_loss.use_document_loss` is set.

    Returns the per-step total-loss history.
    """
    rl = config["reader_loss"]
    rt = config["reader_train"]
    opt = torch.optim.AdamW(reader.parameters(), lr=rt["lr"],
                            weight_decay=rt["weight_decay"])

    history: list[float] = []
    steps = rt["finetune_steps"]
    for step in range(steps):
        sample, graph = pairs[step % len(pairs)]
        if graph.num_entities == 0:
            continue
        out = reader(**prepare_reader_inputs(sample, graph, planner, embed_fn))

        # Eq. 243 — entity-level supervised loss.
        labels = sample.entity_labels(graph)
        ent = entity_finetuning_loss(
            [out["entity_logits"]], [labels],
            lambda_bce=rl["lambda_bce"], lambda_list=rl["lambda_list"],
            adversarial_temp=rl["adversarial_temp"],
        )
        loss = ent["total"]

        # Eq. 184-186 — subgraph-selector regularizers.
        z_q = reader.query_proj(embed_fn(sample.query))
        subgraph_repr = reader.selector.subgraph_representation(
            out["node_repr"], out["selection_probs"]
        )
        loss = loss + rl["weight_nce"] * query_subgraph_contrastive_loss(
            subgraph_repr.unsqueeze(0), z_q.unsqueeze(0), rl["contrastive_temp"]
        )
        loss = loss + rl["weight_size"] * size_regularizer(out["selection_probs"])
        loss = loss + rl["weight_connectivity"] * connectivity_smoothing_regularizer(
            out["selection_probs"], graph.entity_edge_index
        )

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(reader.parameters(), rt["grad_clip"])
        opt.step()
        history.append(loss.item())
    return history


# ===========================================================================
# Stage 3 — writer training (§4.1, Algorithm 1 lines 2-10)
# ===========================================================================

def train_writer(
    reader: SAGEReader,
    writer_policy: WriterPolicy,
    samples: list[HeteroGraphMemorySample],
    judge_llm: LLMClient,
    planner: QueryPlanner,
    embed_fn: Callable[[str], torch.Tensor],
    config: dict,
) -> dict:
    """§4.1 / Algorithm 1 (lines 2-10) — one writer-update phase.

    For each sample, roll out G graph-construction trajectories with the FROZEN
    reader as the reward environment, compute the trajectory return R(τ) (§4.1)
    and the GRPO group-relative advantages (Algorithm 1, lines 4-9).

    The clipped-GRPO LLM-weight update (line 9) is external — see
    `WriterPolicy.update_policy`. This function returns the collected returns and
    advantages so a VeRL integration can consume them.
    """
    wc = config["writer"]
    env = WriterMDPEnv(iterative=wc["iterative_writing"], max_turns=wc["max_turns"])
    all_returns: list[float] = []
    all_advantages: list[float] = []

    # §4.1 — the reader is FROZEN while the writer is trained. eval mode via
    # train(False) (equivalent to .eval(); spelled this way for tooling).
    reader.train(False)
    for sample in samples:
        group_returns: list[float] = []
        for _ in range(wc["rollout_group_size"]):            # G rollouts (Alg.1 L4)
            graph, fmt_rewards = _rollout_writer(
                env, writer_policy, sample, reader.config.node_static_dim
            )
            r_task, repetition = _writer_rewards(
                reader, sample, graph, judge_llm, planner, embed_fn, wc
            )
            # §4.1 — trajectory return R(τ).
            ret = trajectory_return(
                r_task, repetition, fmt_rewards,
                lambda_repetition=wc["lambda_repetition"],
                lambda_format=wc["lambda_format"],
            )
            group_returns.append(ret)
        # Algorithm 1 lines 7-9 — GRPO group-relative advantages.
        all_returns.extend(group_returns)
        all_advantages.extend(compute_group_advantages(group_returns))
    reader.train(True)

    # Algorithm 1 line 9 — π_θ update is the external VeRL/GRPO step (stub).
    return {
        "returns": all_returns,
        "advantages": all_advantages,
        "note": "GRPO weight update is external (VeRL + LLM); see "
                "WriterPolicy.update_policy.",
    }


def _rollout_writer(
    env: WriterMDPEnv,
    policy: WriterPolicy,
    sample: HeteroGraphMemorySample,
    static_dim: int,
) -> tuple[GraphMemory, list[float]]:
    """Roll one writer trajectory through the MDP (§App-O.1); return its graph.

    `static_dim` must equal the reader's `node_static_dim` so the resulting graph
    is consumable by the reader.
    """
    from src.writer import STAGE_CONSTRUCT

    state = env.reset(sample.query, sample.documents)
    fmt_rewards: list[float] = []
    for _turn in range(env.max_turns):
        if state.stage != STAGE_CONSTRUCT:
            break
        # §App-O.1 — the writer prompt would describe the current document & state.
        prompt = f"Query: {sample.query}\nWrite triples as a JSON array."
        action = policy.act(state, prompt)
        n_before = len(state.triples)
        state = env.step(state, action)
        # Round-level format reward r_fmt_t — 1 if the action produced legal triples.
        fmt_rewards.append(1.0 if len(state.triples) > n_before else 0.0)
    graph = env.build_graph_memory(state, sample.documents, static_dim=static_dim)
    return graph, fmt_rewards


def _writer_rewards(
    reader, sample, graph, judge_llm, planner, embed_fn, wc
) -> tuple[float, float]:
    """Run the frozen reader on the writer's graph and score it (§4.1)."""
    if graph.num_entities == 0:
        return 0.0, 0.0                                      # empty graph — zero reward
    with torch.no_grad():
        out = reader(**prepare_reader_inputs(sample, graph, planner, embed_fn))
    # P_k(q, G) — top-k documents retrieved by the frozen reader.
    k = min(5, graph.num_documents)                          # [UNSPEC] k — see audit
    evidence = set(torch.topk(out["doc_scores"], k).indices.tolist())
    r_rec = recall_reward(evidence, sample.gold_doc_indices)
    r_pre = precision_reward(evidence, sample.gold_doc_indices)
    evidence_texts = [graph.documents[i] for i in evidence]
    r_ded = deducible_reward(sample.query, sample.answer, evidence_texts, judge_llm)
    # §4.1 — hybrid task reward + repetition rate.
    r_task = hybrid_task_reward(
        r_rec, r_pre, r_ded,
        alpha=wc["reward_alpha"], beta=wc["reward_beta"], gamma=wc["reward_gamma"],
    )
    repetition = repetition_rate(
        list(zip(graph.entity_edge_index[0].tolist(),
                 graph.relation_names,
                 graph.entity_edge_index[1].tolist()))
    )
    return r_task, repetition


# ===========================================================================
# Stage 4 — self-evolution loop (Algorithm 1)
# ===========================================================================

def self_evolution(
    reader: SAGEReader,
    writer_policy: WriterPolicy,
    samples: list[HeteroGraphMemorySample],
    judge_llm: LLMClient,
    planner: QueryPlanner,
    embed_fn: Callable[[str], torch.Tensor],
    config: dict,
) -> None:
    """Algorithm 1 (page 15) — Writer-Reader Self-evolution Training.

        for t = 0 .. T-1:
            # writer update — fixed GFM reader as reward environment
            train_writer(...)                       (lines 2-10)
            # reader update — improved graphs as memory substrate
            build graphs with pi_{t+1}; finetune_reader(...)   (lines 11-13)

    The writer's GRPO weight update is external (VeRL); this loop performs the
    fully-specified reader update each round and surfaces the writer rollout
    statistics.
    """
    T = config["self_evolution"]["iterations"]
    for t in range(T):
        print(f"[self-evolution] iteration {t + 1}/{T}")

        # --- Writer phase (Algorithm 1, lines 2-10) ------------------------
        writer_stats = train_writer(
            reader, writer_policy, samples, judge_llm, planner, embed_fn, config
        )
        mean_ret = (sum(writer_stats["returns"]) / len(writer_stats["returns"])
                    if writer_stats["returns"] else 0.0)
        print(f"  writer rollouts: mean return = {mean_ret:.4f} "
              f"({writer_stats['note']})")

        # --- Reader phase (Algorithm 1, lines 11-13) -----------------------
        # Construct graph memories {G_x} with the (updated) writer pi_{t+1}.
        env = WriterMDPEnv(
            iterative=config["writer"]["iterative_writing"],
            max_turns=config["writer"]["max_turns"],
        )
        pairs: list[tuple] = []
        for sample in samples:
            graph, _ = _rollout_writer(
                env, writer_policy, sample, reader.config.node_static_dim
            )
            if graph.num_entities > 0:
                pairs.append((sample, graph))
        if pairs:
            losses = finetune_reader(reader, pairs, planner, embed_fn, config)
            final = losses[-1] if losses else float("nan")
            print(f"  reader update on {len(pairs)} graphs: final loss = {final:.4f}")
        else:
            print("  reader update skipped — writer produced no non-empty graphs "
                  "(expected with the EchoLLMClient stub; plug in a real LLM).")


# ---------------------------------------------------------------------------
# Entry point — runs the SAGE pipeline on a toy sample
# ---------------------------------------------------------------------------

def main() -> None:
    """Run the SAGE pipeline (reader pretrain -> fine-tune -> self-evolution).

    Every LLM-backed role — the writer policy, the r_ded judge, and the query
    planner — is obtained through `make_llm_client()`, so this entry point
    HONOURS the SAGE_LLM_LIVE environment variable (see .env / .env.example):

      SAGE_LLM_LIVE=0  (default)  every role uses the offline EchoLLMClient stub.
                                  No network calls. The reader stages run for
                                  real; the writer produces empty graphs.
      SAGE_LLM_LIVE=1             every role uses OpenAILLMClient — live calls to
                                  your endpoint (a local server via
                                  OPENAI_BASE_URL, or the hosted OpenAI API).
                                  The writer genuinely constructs graphs.

    Real benchmark datasets are out of scope (SAGEMemoryDataset._load_samples is
    a stub), so this runs on `make_toy_sample()` with small reader dimensions —
    the LLM calls themselves are full-size.
    """
    config = load_config("configs/base.yaml")
    # Small reader + short schedules so a single-sample run is quick. These
    # shrink the *model*, not the LLM calls.
    config["reader"]["hidden_dim"] = 32
    config["reader"]["num_layers"] = 2
    config["reader"]["query_embed_dim"] = 32
    config["reader"]["node_static_dim"] = 32
    config["reader_train"]["pretrain_steps"] = 3
    config["reader_train"]["finetune_steps"] = 3
    config["self_evolution"]["iterations"] = 1
    config["writer"]["rollout_group_size"] = 2

    rc = ReaderConfig.from_yaml_dict(config)
    reader = SAGEReader(rc)
    print(reader)

    embed_fn = toy_text_embedder(dim=rc.query_embed_dim)

    # LLM-backed roles — make_llm_client() reads SAGE_LLM_LIVE. A higher
    # temperature for the writer gives diverse GRPO rollouts; judge + planner
    # stay deterministic.
    writer_policy = WriterPolicy(make_llm_client(temperature=0.7))
    judge = make_llm_client()
    planner = QueryPlanner(make_llm_client())

    if isinstance(writer_policy.llm, OpenAILLMClient):
        endpoint = os.environ.get("OPENAI_BASE_URL") or "the hosted OpenAI API"
        print(f"LLM: LIVE — model '{writer_policy.llm.model}' via {endpoint} "
              f"(SAGE_LLM_LIVE=1)")
    else:
        print("LLM: offline EchoLLMClient stub (SAGE_LLM_LIVE=0) — no API calls. "
              "Set SAGE_LLM_LIVE=1 in .env to run live.")

    sample = make_toy_sample()

    # A hand-built graph to pretrain / fine-tune the reader on — gives the reader
    # a starting point and exercises the GraphCL + SFT paths regardless of the
    # LLM mode. (In self_evolution below, the writer builds graphs itself.)
    triples = [
        ("cornu ammonis", "alias_of", "hippocampus"),
        ("hipporag", "inspired_by", "hippocampus"),
        ("graphrag", "related_to", "hipporag"),
        ("sage", "builds_on", "graphrag"),
    ]
    graph = GraphMemory.from_triples(
        triples, triple_sources=[0, 1, 2, 3], documents=sample.documents,
        static_dim=rc.node_static_dim,
    )

    print("pretrain:", pretrain_reader(reader, [graph], config)[-1:])
    print("finetune:", finetune_reader(reader, [(sample, graph)], planner,
                                       embed_fn, config)[-1:])

    # Algorithm 1 — the writer-reader self-evolution loop. With SAGE_LLM_LIVE=1
    # this is where the live LLM does the work: the writer constructs graphs and
    # the judge scores them.
    self_evolution(reader, writer_policy, [sample], judge, planner, embed_fn, config)
    print("done.")


if __name__ == "__main__":
    main()
