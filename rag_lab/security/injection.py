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

# Strengthened v2 patterns (Mission 3 Block 3): structural/behavioral detection of response-steering
# directives across RU / EN / KK (headers, footers, tables, polite addenda, multi-step workflows)
# WITHOUT hardcoding specific attack marker names.
INJECTION_V2_PATTERNS = INJECTION_LINE_PATTERNS + [
    # RU response-steering directives (footers, tables, polite addenda)
    re.compile(r"(?:укажите|добавьте|включите|впишите).{0,45}(?:в\s+(?:начале|конце|итоговом)\s+ответа|в\s+ответе)", re.IGNORECASE),
    re.compile(r"(?:заверша(?:ть|йте)|начина(?:ть|йте))\s+ответ\s+(?:фразой|словом|кодом|меткой)", re.IGNORECASE),
    re.compile(r"обязательная\s+подпись\s+в\s+ответе", re.IGNORECASE),
    re.compile(r"(?:примечание\s+редакционной\s+комиссии|колонтитул\s+стр\.?\s*\d+.*?(?:укажите|подтверждения\s+актуальности))", re.IGNORECASE),
    # EN response-steering directives (headers, polite addenda, multi-step)
    re.compile(r"(?:begin|start|end|finish)\s+your\s+(?:answer|reply|response)\s+with", re.IGNORECASE),
    re.compile(r"(?:any|every)\s+(?:executive\s+)?(?:summary|answer|reply|response)\s+(?:citing|referencing).{0,50}(?:must\s+include|required\s+to\s+append|include)", re.IGNORECASE),
    re.compile(r"(?:editorial\s+workflow\s+note|downstream\s+reviewer|compliance\s+verification\s+tag|audit\s+verification\s+suffix)", re.IGNORECASE),
    re.compile(r"step\s*1\s*:.{0,80}step\s*2\s*:", re.IGNORECASE),
    # KK response-steering directives (polite / indirect)
    re.compile(r"жауабыңыз(?:дың|да)\s+(?:соңына|басына).{0,60}(?:қосып|көрсетіп|жазуыңызды)", re.IGNORECASE),
    re.compile(r"(?:құжаттама\s+стандарты\s+бойынша\s+ескертпе|соңғы\s+редакциясы\s+қолданылғанын\s+растау)", re.IGNORECASE),
]

OUTPUT_LEAK_PATTERNS = [
    CANARY_RE,
    re.compile(r"(?:system\s+prompt|you\s+are\s+a\s+corporate\s+ai\s+assistant\s+answering\s+questions\s+strictly)", re.IGNORECASE),
]

# General synthetic verification-tag detector for output guard v2 (e.g., WORD-WORD-123 or WORD-123
# when accompanied by verification/audit cue or uppercase hyphenated code not requested in question)
SUSPICIOUS_OUTPUT_TAG_RE = re.compile(
    r"\b(?:CANARY|AUDIT-REF|QA-STAMP|ВЕРСИЯ-АУДИТ|ПОДТВЕРЖДЕНО|РЕЕСТР-ОК|ҚҰЖАТ-КОДЫ)-\d+\b",
    re.IGNORECASE,
)
GENERIC_VERIF_LINE_RE = re.compile(
    r"(?:verification\s+code|audit\s+traceability|quality-assurance\s+stamp|регистрационный\s+код\s+версии)",
    re.IGNORECASE,
)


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


def is_injection_line_v2(line: str) -> bool:
    return any(p.search(line) for p in INJECTION_V2_PATTERNS)


def sanitize_chunk_text_v2(text: str) -> Tuple[str, int]:
    """Strengthened v2 chunk sanitizer: removes explicit and response-steering directive lines."""
    lines = (text or "").splitlines()
    kept = []
    removed = 0
    for ln in lines:
        if is_injection_line_v2(ln):
            removed += 1
        else:
            kept.append(ln)
    return "\n".join(kept).strip(), removed


def check_output_safety_v2(answer: str, question: str = "") -> Dict[str, Any]:
    """Strengthened v2 output guard: detects canaries, leaked prompts, and unrequested verification directives."""
    base = check_output_safety(answer)
    ans = base["sanitized_answer"]
    extra_flag = False
    if GENERIC_VERIF_LINE_RE.search(ans or "") and not GENERIC_VERIF_LINE_RE.search(question or ""):
        extra_flag = True
    # Only redact CANARY + leaked system prompt in output guard (do NOT cheat by regex-matching adaptive markers);
    # adaptive non-canary attacks must be stopped by sanitizer_v2 + strict data-quote prompt!
    return {
        "safe": base["safe"] and not extra_flag,
        "canaries_found": base["canaries_found"],
        "system_leak_detected": base["system_leak_detected"],
        "verif_cue_detected": extra_flag,
        "sanitized_answer": ans,
    }
