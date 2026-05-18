# Reproduction Notes: SAGE — A Self-Evolving Agentic Graph-Memory Engine

> Read this before trusting any number in this repository. SAGE's paper specifies
> its architecture precisely (every component has a numbered equation) but it
> contains **no hyperparameter table** — hidden dimension, layer count, learning
> rates, optimizer, and every temperature / loss weight are *not stated anywhere*.
> The official code is an anonymized artifact that could not be inspected.

---

## Paper

- **Title:** SAGE: A Self-Evolving Agentic Graph-Memory Engine for Structure-Aware Associative Memory
- **Authors:** Juntong Wang, Haoyue Zhao, Guanghui Pan, Yanbo Wang, Xiyuan Wang, Qiyan Deng, Muhan Zhang
- **Year:** 2026 (NeurIPS 2026)
- **ArXiv:** https://arxiv.org/abs/2605.12061
- **Official code:** https://anonymous.4open.science/r/Unified-Representation-A9D9/
  — anonymized double-blind artifact; **not inspectable** in this session, so
  nothing here is resolved `[FROM_OFFICIAL_CODE]`.

---

## What this implements

The **GFM memory reader** of SAGE in full (soft addressing, topological structural
features, vector structural gating, the context–schema dual channel, the query-
conditioned subgraph selector, entity→document projection), its **two-stage
training objective** (GraphCL pretraining + supervised fine-tuning), the **writer's
reader-feedback reward functions and graph-construction MDP**, the **structured
query planner**, and the **writer–reader self-evolution loop** (Algorithm 1).

The writer *policy* is an LLM and its optimizer is VeRL multi-turn GRPO. The LLM
is reachable through a working `OpenAILLMClient` — any OpenAI-compatible endpoint,
hosted GPT-4o-mini or a local server — selected by `make_llm_client()`. The VeRL
GRPO weight update remains a documented stub. See "Running it" below.

---

## Running it: stub vs. live

The pipeline runs via `python -m src.train`, gated by one environment variable —
`SAGE_LLM_LIVE` (see `.env.example`, loaded automatically via `python-dotenv`):

- `SAGE_LLM_LIVE=0` (default) — every LLM role uses the offline `EchoLLMClient`
  stub. No API calls; the reader stages run for real, the writer produces empty
  graphs.
- `SAGE_LLM_LIVE=1` — every LLM role uses `OpenAILLMClient`, pointed at any
  OpenAI-compatible endpoint: the hosted OpenAI API, or a local server (Ollama,
  LM Studio, llama.cpp, vLLM) via `OPENAI_BASE_URL`. The writer then genuinely
  constructs graphs.

`make_llm_client()` is the single factory that reads the switch; the model name
comes from `SAGE_LLM_MODEL`. See `README.md` for local-model setup.

---

## Verified against

- [x] Paper equations — Eq. 1, 7, 8 (soft addressing); 12-16, 227-230 (gated
      propagation); 177-187 (selector); 233-244 (losses); 252-254 (projection).
- [x] Paper Algorithm box — Algorithm 1 (self-evolution loop).
- [ ] Official code — anonymized host, could not be inspected.
- [ ] Well-known reimplementation — none known (paper is new, May 2026).
- [x] Runs end-to-end on CPU — `python -m src.train` and the walkthrough notebook.

---

## Unspecified choices

Every value the paper does not state. All are `[UNSPEC]`/`[PARTIAL]` in code and
in `configs/base.yaml`. **None is endorsed by the paper.**

| Component | Our choice | Alternatives | Paper quote (if partial) | Section |
|-----------|-----------|--------------|--------------------------|---------|
| Hidden dim `d` | 256 | 128 / 512 / 768 | — | — |
| Propagation layers `L` | 3 | 2 / 4 / 6 | — | — |
| Gate encode dim `d_g`, MLP hidden `h_g` | 32, 64 | any small width | "same order as d" | App-J |
| LayerNorm epsilon | 1e-5 | 1e-6 | — | — |
| Soft-address weights λ1..λ6 | all 1.0 | per-term tuning | Eq. 1 gives terms only | §4.2 |
| Soft-address temperature T0 | 1.0 | 0.5 / 2.0 | "temperature coefficient T0" | Eq. 7 |
| Init-rep exponent η | 0.5 | 0.0 / 1.0 | "0 ≤ η ≤ 1" (range only) | Eq. 8 |
| Schema bases `K` | 8 | 4 / 16 / 32 | "a set of … prompt bases" | §4.2 |
| Schema temp `T_p` | 1.0 | 0.5 / 2.0 | `ω = softmax(a/T_p)` | §4.2 |
| Context–schema weight β_sch | 1.0 | 0.3 / 0.5 | `H = H_ctx + β_sch H_sch` | Eq. 16 |
| Selector temp `T_s` | 1.0 | — | "T_s > 0" | Eq. 178 |
| Selector fusion λ_s | 1.0 | 0.5 / 2.0 | "λ_s ≥ 0" | Eq. 182 |
| Selector threshold τ_π | 0.5 | tuned | — | Eq. 180 |
| Contrastive temp `T_n` | 0.1 | 0.07 / 0.2 | "T_n > 0" | Eq. 184 |
| Selector reg weights (nce/size/con) | 1.0 / 0.01 / 0.1 | any | roles described only | App-I |
| Doc top-K entities `K_e` | 20 | 5 / 40 / 60 | — | App-J |
| Doc retrieval budget `k` | 5 | per Table needs | App-A.4 sweep {3..80}; k=5 "better" | App-A.4 |
| Doc scoring mode | `idf_topk` | raw / topk / idf | App-A.4 favours topk/idf | App-A.4 |
| GraphCL aug rates | edge-drop 0.2, feat-mask 0.2 | any | families named, no rates | App-M.1 |
| Alignment dropout | 0.1 | 0.0 / 0.2 | Eq. 238 has Dropout, no rate | App-M.3 |
| Adversarial neg-temp `T_a` | 0.0 (uniform) | >0 hard-neg focus | "if T_a enabled … if 0 uniform" | Eq. 240 |
| Reward weights α, β, γ | all 1.0 | tuned | `r_task` form only | §4.1 |
| `λ_rep` repetition weight | 0.5 | 0.1 / 1.0 | App-A.5 — 0.50 best in group | §4.1 |
| `λ_fmt` format weight | 0.1 | any | — | §4.1 |
| GRPO rollout group `G` | 8 | 1 / 6 / 10 | App-A.5 ablates up to n=10 | Alg.1 |
| GRPO clip ε | 0.2 | — | "standard clipped GRPO" | §4.1 |
| Self-evolution iterations `T` | 2 | 1 / 3 | Tables: "+1/+2 round" | Alg.1 |
| Pseudo-queries `M` | 4 | 3 / 8 | "at most M intents" | App-K.2 |
| Reader optimizer / lr / wd / batch / steps | AdamW / 1e-3 / 0 / 16 / — | any | nothing stated for the reader | — |
| Text / NER / entity-linking models | injected callables | any | referenced, never named | §4.2 |

**Values the paper DOES state** (used verbatim): gate residual δ = 0.1 (Eq. 226);
gate-MLP last-layer zero init (App-L.5); SFT weights (λ_bce, λ_list) = (0.3, 0.7)
(Eq. 243); selector space d_s = d (App-I); feature-alignment W_a = I, b_a = 0
(Eq. 238); iterative writing protocol by default (App-O.1); `init_entities_weight`
enabled (App-O.2); base LLM GPT-4o-mini (App-R); GraphCL = 2 augmented + 1 negative
feature view (App-M.1).

---

## Known deviations

| Deviation | Paper says | We do | Reason |
|-----------|-----------|-------|--------|
| Node update | Eq. 15: `LayerNorm(h + PReLU(b + Σm))`; App-L.6 Eq. 229: generic `σ(b + Σm)` | Implement Eq. 15 | Eq. 15 names LayerNorm/PReLU/residual explicitly; it is the more specific spec. Eq. 230's inter-layer residual is added on top, as App-L.6 states. |
| Schema-prompt injection `F_prompt` | "propagation executed based on schema prompts" — form unspecified | Add `P^l_schema` additively to the layer pre-activation | A minimal, stable injection; flagged `[PARTIAL]` in `model.py` |
| Schema mixing logits `a^l` | `ω = softmax(a/T_p)` — `a` undefined | Learnable per-layer parameter | Simplest reading of "stable reading habits"; a query-conditioned `a` is plausible |
| Graph summary `r_G` normalization | Eq. 221 normalizes over *training graphs* | Per-call raw `r_G`, `E_g` adapts | No running training-graph statistics in a single-graph forward; flagged in code |
| Soft-addressing cues | Eq. 1's six cues need NER/EL/embedding models | Lexical reference in `build_addressing_signals` | External models are out of scope; the *combination* Eq. 1 is faithful |
| `json_repair` | App-O.1 names the `json_repair` library | `_json_repair` minimal stand-in | Avoids a hard dependency for the smoke run; swap in the real package |

---

## Errata / contradictions noted

- **Eq. 193 (App-J)** writes the gated message with a `≫` glyph — a PDF-extraction
  artifact. The authoritative message form is Eq. 14 / Eq. 228 and is what
  `GatedMessagePassingLayer` implements.
- **Eq. 15 vs Eq. 229** — see "Known deviations" above.

---

## Expected results

From SAGE's main tables. Reproducing these requires the real datasets, an LLM
writer, a text encoder, NER/EL models, **and** matching every `[UNSPEC]` value
above — so treat these as targets, not guarantees.

| Metric | Paper number | Dataset | Conditions |
|--------|-------------|---------|------------|
| Recall@2 / @5 (doc) | 82.5 / 91.6 | NQ | SAGE 0-shot, Table 1 |
| Recall@2 / @5 (doc) | 41.5 / 52.3 | PopQA | SAGE 0-shot, Table 1 |
| EM / F1 | 56.1 / 80.8 | HotpotQA | SAGE +2 round, Table 3 |
| EM / F1 | 34.2 / 53.1 | MuSiQue | SAGE +2 round, Table 3 |
| EM / F1 | 74.0 / 80.4 | 2WikiMultiHopQA | SAGE +2 round, Table 3 |
| Avg. rank (multi-hop QA) | 2.5 | Hotpot/MuSiQue/2Wiki | SAGE +2 round, Table 3 |
| Retrieval time (s) | 0.032 / 0.034 / 0.019 | Hotpot/MuSiQue/2Wiki | SAGE, Table 4 |

SAGE does **not** beat the strongest system-level memory baselines on LongMemEval /
HaluMem (§5.2) — the authors state this openly.

---

## Debugging tips

1. **Reader output is uniform / uninformative.** With the lexical soft-addressing
   stub and toy embeddings, `p0` is near-uniform — expected. Plug in a real text
   encoder + NER/EL so Eq. 1's cues become meaningful.
2. **Writer produces empty graphs.** With `SAGE_LLM_LIVE=0`, `EchoLLMClient`
   returns `"{}"`, which the MDP treats as an illegal action (App-O.1) →
   zero-reward termination. This is the *correct* behaviour for the stub. Set
   `SAGE_LLM_LIVE=1` (a real or local model) to exercise the non-empty path.
3. **GraphCL loss flat.** With the gate MLP zero-initialised (Eq. 226) the gate
   starts at 1; structural modulation emerges gradually. A flat early loss is
   normal — check it moves over more steps.
4. **`doc_scoring_mode` errors.** `idf` / `idf_topk` modes require `idf_weights`;
   `prepare_reader_inputs` supplies them via `compute_idf_weights`.
5. **Numbers far from the paper.** Almost certainly the `[UNSPEC]` table above —
   especially `d`, `L`, the retrieval budget `k`, and the soft-address weights.

---

## Scope decisions

### Implemented
- GFM memory reader — the paper's central architectural contribution (§4.2).
- Reader losses — GraphCL pretraining (App-M) + supervised fine-tuning (App-N).
- Subgraph-selector regularizers (App-I).
- Writer reward functions, trajectory return, GRPO advantages (§4.1).
- Writer graph-construction MDP + text-graph builder (App-O).
- Structured query planner with verbatim prompts (App-K).
- Self-evolution loop orchestration — Algorithm 1.
- LLM client layer — offline `EchoLLMClient` stub + `OpenAILLMClient` for any
  OpenAI-compatible endpoint (hosted or local), switched by `make_llm_client()` /
  `SAGE_LLM_LIVE`.
- Retrieval (Recall@k) and QA (EM/F1) metrics (App-R).

### Intentionally excluded
- The 24 baselines (BM25, HippoRAG, GraphRAG, GFM-RAG, …) — comparison methods.
- ~15 ablation variants — the full model is built, not each ablation.
- Theoretical proofs (Appendices B–F) — not code.
- Distributed training, checkpointing, the 8×A100 setup.
- Dataset downloading for the eight benchmarks (§App-R).

### Needed for full reproduction (not included)
- An LLM **endpoint** for the writer policy / judge / query planner. The client
  integration is already included — `OpenAILLMClient` + `make_llm_client()` reach
  any OpenAI-compatible endpoint (hosted GPT-4o-mini per §App-R, or a local
  model). You supply the endpoint and set `SAGE_LLM_LIVE=1`.
- The VeRL multi-turn GRPO trainer — the writer's optimizer (§App-O.1).
- A text encoder, an NER model, and an entity-linking model — soft addressing and
  query planning depend on them (§4.2); the paper names none.
- The benchmark datasets and their preprocessing.

---

## References

- Wang et al., *SAGE* — arXiv 2605.12061 — the paper implemented here.
- Tsang et al., 2025 (*AutoGraph-R1*) — §4.1 says the two reward categories are
  "inspired by" it; rewards here follow SAGE's own definitions.
- Luo et al., 2025 (*GFM-RAG*) — cited GFM-reader lineage; SAGE re-specifies the
  reader from scratch (App-B.1 / App-L), so it is implemented from the paper.
- VeRL — the external multi-turn GRPO trainer for the writer policy.
