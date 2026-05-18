"""
SAGE — Evaluation metrics

Paper: https://arxiv.org/abs/2605.12061
Implements: the retrieval and QA metrics reported in SAGE's results tables.

Section references:
  §App-R    — "we report Recall@2 and Recall@5 ... Exact Match (EM), F1 score,
              Precision (P), and Recall (R)"
  Tables 1, 3, 9 — Recall@2/5 (document & entity level), EM / F1

These are metric functions only — they take predictions/targets and return
numbers (no data loading, no model loading), per the paper2code scope rules.
"""

from __future__ import annotations

import re
import string

import torch

from src.writer import token_f1   # token-level F1 — shared with r_ans (§4.1)


# ---------------------------------------------------------------------------
# Retrieval metrics — §App-R, Tables 1 / 9
# ---------------------------------------------------------------------------

def recall_at_k(scores: torch.Tensor, gold_indices: set, k: int) -> float:
    """§App-R — Recall@k: fraction of gold items appearing in the top-k by score.

    Args:
        scores:       ranking scores (e.g. doc_scores from the reader) — shape (N,)
        gold_indices: indices of the gold items (D⁺ for documents)
        k:            cutoff (SAGE reports k = 2 and k = 5)
    """
    if not gold_indices:
        return 0.0
    k = min(k, scores.numel())
    topk = set(torch.topk(scores, k).indices.tolist())
    return len(topk & gold_indices) / len(gold_indices)


def retrieval_metrics(
    scores: torch.Tensor,
    gold_indices: set,
    ks: tuple = (2, 5),
) -> dict:
    """§App-R — compute Recall@k for every k in `ks` (default 2 and 5)."""
    return {f"recall@{k}": recall_at_k(scores, gold_indices, k) for k in ks}


# ---------------------------------------------------------------------------
# QA metrics — §App-R, Table 3
# ---------------------------------------------------------------------------

def _normalize_answer(text: str) -> str:
    """SQuAD-style answer normalization: lowercase, strip punctuation & articles.

    [UNSPEC] §App-R names "Exact Match (EM)" and "F1" but not the normalization.
    We use the canonical SQuAD `normalize_answer`, the de-facto standard for EM/F1
    on the multi-hop QA benchmarks SAGE uses (HotpotQA, 2Wiki, MuSiQue).
    """
    text = text.lower()
    text = "".join(ch for ch in text if ch not in set(string.punctuation))
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    return " ".join(text.split())


def exact_match(prediction: str, reference: str) -> float:
    """§App-R — Exact Match: 1.0 iff normalized prediction == normalized reference."""
    return float(_normalize_answer(prediction) == _normalize_answer(reference))


def f1(prediction: str, reference: str) -> float:
    """§App-R — token-level F1 between normalized prediction and reference."""
    return token_f1(_normalize_answer(prediction), _normalize_answer(reference))


def qa_metrics(predictions: list[str], references: list[str]) -> dict:
    """§App-R, Table 3 — corpus-level Exact Match and F1 (percentages).

    When a reference has aliases, pass the best alias per item, or call
    `exact_match` / `f1` with a max over aliases (SAGE's r_ans does this, §4.1).
    """
    if not predictions:
        return {"exact_match": 0.0, "f1": 0.0}
    ems = [exact_match(p, r) for p, r in zip(predictions, references)]
    f1s = [f1(p, r) for p, r in zip(predictions, references)]
    return {
        "exact_match": 100.0 * sum(ems) / len(ems),   # reported as % (Table 3)
        "f1": 100.0 * sum(f1s) / len(f1s),
    }
