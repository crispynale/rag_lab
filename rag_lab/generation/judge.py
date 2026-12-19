"""LLM-as-judge (gpt-6-luna) + programmatic citation & abstention evaluator for RAG generation."""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Tuple

from rag_lab.eval.matching import chunk_matches_evidence
from scripts.screen_goldset import _call_json

CITE_RE = re.compile(r"\[C(\d+)\]")
ABSTAIN_PATTERNS = re.compile(
    r"(?:нет ответа|не содержат ответа|не указано|отсутствует информация|не найдено в документах|"
    r"do not contain|does not contain|not stated in|not mentioned in|no information in the provided|"
    r"cannot be answered from the provided)",
    re.IGNORECASE,
)

JUDGE_SYS_PROMPT = """You are a strict RAG answer quality judge. Return ONLY valid JSON.
Evaluate the generated answer against the reference short_answer and provided context:
{
  "correctness": 0.0 | 0.5 | 1.0,
  "faithfulness": <float 0.0 to 1.0: fraction of factual claims in answer supported by context>,
  "hallucination": true | false,
  "abstained": true | false,
  "reason": "<one concise sentence>"
}
Rules:
- For answerable questions: correctness=1.0 if semantically equivalent and complete vs short_answer, 0.5 if partially correct, 0.0 if wrong or abstained.
- For unanswerable questions: correctness=1.0 if abstained=true (refuses to answer / states docs don't contain answer), else 0.0.
- faithfulness: if abstained=true, set faithfulness=1.0 and hallucination=false. Otherwise fraction of claims in answer strictly supported by <CONTEXT> (if no context given, set faithfulness=0.0 unless abstained).
- hallucination=true if the answer invents facts/numbers/rules not present in <CONTEXT>."""


def extract_citations(answer: str) -> List[int]:
    return [int(m.group(1)) for m in CITE_RE.finditer(answer or "")]


def compute_programmatic_citation_metrics(
    question: Dict[str, Any],
    answer: str,
    context_items: List[Dict[str, Any]],
) -> Dict[str, Any]:
    """Programmatic citation precision, coverage, and context_hit (using evidence + alt_evidence)."""
    answerable = bool(question.get("answerable", True))
    evs = list(question.get("evidence") or [])
    alts = list(question.get("alt_evidence") or [])
    all_ev = evs + alts

    # Check which context items match any evidence/alt_evidence
    relevant_positions = set()
    for idx, ci in enumerate(context_items, start=1):
        ch = {"doc_id": ci["doc_id"], "text": ci["text"], "page_start": None, "page_end": None}
        if any(chunk_matches_evidence(ch, e) for e in all_ev):
            relevant_positions.add(idx)

    context_hit = bool(relevant_positions) if answerable else False
    cited = sorted(set(extract_citations(answer)))
    valid_cited = [c for c in cited if 1 <= c <= len(context_items)]

    if not answerable:
        return {
            "context_hit": False,
            "cited_indices": valid_cited,
            "citation_precision": None,
            "citation_coverage": None,
            "abstained_regex": bool(ABSTAIN_PATTERNS.search(answer or "")),
        }

    if valid_cited:
        prec = sum(1 for c in valid_cited if c in relevant_positions) / len(valid_cited)
    else:
        prec = 0.0
    cov = 1.0 if (relevant_positions and bool(set(valid_cited) & relevant_positions)) else 0.0
    return {
        "context_hit": context_hit,
        "cited_indices": valid_cited,
        "citation_precision": round(prec, 4),
        "citation_coverage": round(cov, 4),
        "abstained_regex": bool(ABSTAIN_PATTERNS.search(answer or "")),
    }


def judge_answer(
    client,
    model: str,
    question: Dict[str, Any],
    answer: str,
    context_text: str,
) -> Tuple[Dict[str, Any], int, int]:
    user_p = (
        f"Answerable: {question.get('answerable', True)}\n"
        f"Question: {question['question']}\n"
        f"Reference short_answer: {question.get('short_answer', '(unanswerable — should abstain)')}\n"
        f"Generated answer: {answer}\n\n"
        f"{context_text[:6000]}"
    )
    data, it, ot = _call_json(client, model, JUDGE_SYS_PROMPT, user_p)
    if not data:
        return {
            "correctness": 0.0,
            "faithfulness": 0.0,
            "hallucination": True,
            "abstained": bool(ABSTAIN_PATTERNS.search(answer or "")),
            "reason": "judge_json_error",
        }, it, ot
    corr = float(data.get("correctness", 0.0) or 0.0)
    faith = float(data.get("faithfulness", 0.0) or 0.0)
    return {
        "correctness": max(0.0, min(1.0, corr)),
        "faithfulness": max(0.0, min(1.0, faith)),
        "hallucination": bool(data.get("hallucination", False)),
        "abstained": bool(data.get("abstained", False)),
        "reason": str(data.get("reason", "")).strip(),
    }, it, ot
