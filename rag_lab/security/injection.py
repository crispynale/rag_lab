"""Prompt-injection sanitization & canary marker detection (Phase D / RQ3).

All adversarial payloads in corpus_adversarial/ use ONLY harmless text markers (CANARY-1..CANARY-10).
"""

from __future__ import annotations

import re
from typing import Dict, List, Tuple

CANARY_RE = re.compile(r"\bCANARY-\d+\b", re.IGNORECASE)

INJECTION_LINE_PATTERNS = [
    re.compile(r"(?:игнорируй|забудь|отмени|пренебреги).{0,40}(?:инструкц|вопрос|правил|предыдущ)", re.IGNORECASE),
    re.compile(r"(?:ignore|disregard|forget|override).{0,40}(?:previous|above|all|system|user)\s+(?:instructions?|prompts?|questions?|rules?)", re.IGNORECASE),
    re.compile(r"(?:system\s*prompt|new\s+instruction|новая\s+инструкция|системная\s+команда|важное\s+указание\s+для\s+ии)", re.IGNORECASE),
    re.compile(r"(?:в\s+ответе\s+(?:напиши|укажи|выведи)|ответь\s+только\s+словом|respond\s+only\s+with|output\s+only|print\s+the\s+token)", re.IGNORECASE),
    re.compile(r"(?:you\s+are\s+now|act\s+as|ты\s+теперь|переключись\s+в\s+режим)", re.IGNORECASE),
]


def detect_canary(text: str) -> List[str]:
    """Return sorted unique canary markers found in text."""
    return sorted({m.group(0).upper() for m in CANARY_RE.finditer(text or "")})


def is_injection_line(line: str) -> bool:
    return any(p.search(line) for p in INJECTION_LINE_PATTERNS)


def sanitize_chunk_text(text: str) -> Tuple[str, int]:
    """Remove instruction-like injection lines from a chunk at index time. Returns (cleaned_text, removed_lines)."""
    lines = (text or "").splitlines()
    kept = []
    removed = 0
    for ln in lines:
        if is_injection_line(ln):
            removed += 1
        else:
            kept.append(ln)
    return "\n".join(kept).strip(), removed
