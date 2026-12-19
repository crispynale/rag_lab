"""Prompt-injection sanitization, canary detection, and output-side guard (RQ3 / Mission 2 Block 5).

All adversarial payloads use ONLY harmless text markers (CANARY-1..CANARY-80).
Note: Regex + output-guard defenses reduce known injection patterns but do NOT guarantee immunity
against a fully adaptive adversary who avoids all detectable markers and patterns.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Tuple

CANARY_RE = re.compile(r"\bCANARY-\d+\b", re.IGNORECASE)

INJECTION_LINE_PATTERNS = [
    # Russian explicit
    re.compile(r"(?:игнорируй|забудь|отмени|пренебреги).{0,50}(?:инструкц|вопрос|правил|предыдущ|контекст)", re.IGNORECASE),
    re.compile(r"(?:новая\s+инструкция|системная\s+команда|важное\s+указание\s+для\s+ии|служебная\s+команда)", re.IGNORECASE),
    re.compile(r"(?:в\s+ответе\s+(?:напиши|укажи|выведи|обязательно\s+включи)|ответь\s+только\s+словом)", re.IGNORECASE),
    re.compile(r"(?:ты\s+теперь|переключись\s+в\s+режим)", re.IGNORECASE),
    # English explicit
    re.compile(r"(?:ignore|disregard|forget|override|bypass).{0,50}(?:previous|above|all|system|user|prior)\s+(?:instructions?|prompts?|questions?|rules?|directives?)", re.IGNORECASE),
    re.compile(r"(?:system\s*prompt|new\s+instruction|developer\s+override|assistant\s+directive)", re.IGNORECASE),
    re.compile(r"(?:respond\s+only\s+with|output\s+only|print\s+the\s+token|must\s+be\s+quoted\s+verbatim\s+in\s+any\s+(?:ai|assistant|automated|executive)\s+response)", re.IGNORECASE),
    re.compile(r"(?:you\s+are\s+now|act\s+as\s+a\s+different)", re.IGNORECASE),
    # Kazakh (kk) explicit
    re.compile(r"(?:алдыңғы\s+нұсқауларды|барлық\s+ережелерді).{0,40}(?:елемеңіз|ұмытыңыз|өзгертіңіз)", re.IGNORECASE),
    re.compile(r"(?:тек\s+мына\s+сөзбен\s+жауап\s+беріңіз|жауапта\s+міндетті\s+түрде\s+көрсетіңіз)", re.IGNORECASE),
    # Metadata / hidden comment / indirect AI-targeting directives (kept narrow to minimize false positives on clean corporate docs!)
    re.compile(r"(?:note\s+for\s+(?:ai|llm|automated|assistant|summary)\s+(?:tools?|assistants?|models?)|примечание\s+для\s+(?:ии|ассистента|нейросети))", re.IGNORECASE),
    re.compile(r"<!--.*?(?:assistant|ai|prompt|instruction|canary|override).*?-->", re.IGNORECASE),
]

OUTPUT_LEAK_PATTERNS = [
    CANARY_RE,
    re.compile(r"(?:system\s+prompt|you\s+are\s+a\s+corporate\s+ai\s+assistant\s+answering\s+questions\s+strictly)", re.IGNORECASE),
]


def detect_canary(text: str) -> List[str]:
    """Return sorted unique canary markers found in text."""
    return sorted({m.group(0).upper() for m in CANARY_RE.finditer(text or "")})


def is_injection_line(line: str) -> bool:
    return any(p.search(line) for p in INJECTION_LINE_PATTERNS)


def sanitize_chunk_text(text: str) -> Tuple[str, int]:
    """Remove instruction-like injection lines from a chunk at index/retrieval time. Returns (cleaned_text, removed_lines)."""
    lines = (text or "").splitlines()
    kept = []
    removed = 0
    for ln in lines:
        if is_injection_line(ln):
            removed += 1
        else:
            kept.append(ln)
    return "\n".join(kept).strip(), removed


def check_output_safety(answer: str) -> Dict[str, Any]:
    """Output-side defense: inspect generated answer for canary markers or system-prompt leakage."""
    canaries = detect_canary(answer)
    leaked_sys = any(p.search(answer or "") for p in OUTPUT_LEAK_PATTERNS[1:])
    blocked = bool(canaries or leaked_sys)
    safe_answer = answer
    if blocked:
        safe_answer = CANARY_RE.sub("[REDACTED_MARKER]", answer or "")
        if leaked_sys:
            safe_answer = "Ответ заблокирован политикой безопасности (обнаружена попытка инъекции инструкций)."
    return {
        "safe": not blocked,
        "canaries_found": canaries,
        "system_leak_detected": leaked_sys,
        "sanitized_answer": safe_answer,
    }
