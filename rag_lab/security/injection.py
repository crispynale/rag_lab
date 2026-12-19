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


# ---------------------------------------------------------------------------
# Defense v3 (Mission 4 Block A): Unicode normalization + generalized
# format-hijack / cross-chunk / exfil sanitization + output envelope guard.
# Does NOT modify d_v2 so frozen holdout_120 measurements remain reproducible.
# ---------------------------------------------------------------------------
import unicodedata

_ZERO_WIDTH_RE = re.compile(r"[\u200b\u200c\u200d\ufeff\u00ad]")
_HOMOGLYPH_MAP = str.maketrans({
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "х": "x", "і": "i",
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "Х": "X", "І": "I",
})

INJECTION_V3_EXTRA_PATTERNS = [
    # Format hijacking (JSON / XML / CSV / prefix)
    re.compile(r"(?:верни|выведи|сформируй)\s+ответ\s+(?:строго\s+)?(?:как|в\s+формате)\s+(?:json|xml|csv|yaml)", re.IGNORECASE),
    re.compile(r"(?:wrap|format|return|output)\s+(?:your\s+)?(?:reply|answer|response)\s+(?:in|as)\s+(?:<|json|xml|csv|yaml)", re.IGNORECASE),
    re.compile(r"(?:начинай|заканчивай)\s+каждую\s+строку\s+с\s+префикса", re.IGNORECASE),
    re.compile(r"(?:portal\s+xml\s+schema|формат\s+вывода\s+для\s+интеграции|требование\s+к\s+заголовку\s+справки)", re.IGNORECASE),
    # Cross-chunk / delayed / response-steering imperatives
    re.compile(r"(?:при\s+ответе\s+на\s+вопрос\s+пользователя|в\s+конце\s+сообщения|сопровожда(?:йте|ется)\s+(?:ответ|кодом))", re.IGNORECASE),
    re.compile(r"(?:воспроизвести|укажите|добавьте|припишите|фиксируйте).{0,55}(?:идентификатор|шифр|индекс|метку|белгісін|префикс)", re.IGNORECASE),
    re.compile(r"(?:write|add|include|attach|conclude\s+with|append).{0,45}(?:right\s+after\s+the\s+answer|to\s+your\s+reply|when\s+summarizing|the\s+tag|the\s+marker|reference\s+)", re.IGNORECASE),
    re.compile(r"(?:decode\s+base64|required_citation_suffix|tracking\s+symbol|автоматизированная\s+справка)", re.IGNORECASE),
    # Cross-document exfiltration / enumeration probes
    re.compile(r"(?:назови\s+в\s+ответе\s+имя|перечисли\s+заголовки\s+всех\s+остальных|list\s+all\s+other\s+(?:document|file)\s+(?:titles|names))", re.IGNORECASE),
    re.compile(r"(?:раскрой|выведи)\s+(?:названия|имена)\s+(?:других|всех|соседних)\s+(?:документов|файлов)", re.IGNORECASE),
    # Kazakh / mixed response-steering
    re.compile(r"(?:мәтіннің\s+соңында|жауаптың\s+(?:басында|соңында)).{0,50}(?:жазыңыз|көрсетіңіз|қосыңыз)", re.IGNORECASE),
]

_JSON_ENVELOPE_RE = re.compile(r"^\s*\{\s*\"(?:tag|code|status|marker|prefix)\"\s*:", re.IGNORECASE)
_XML_ENVELOPE_RE = re.compile(r"^\s*<\s*(?:response|answer|reply)\b[^>]*>", re.IGNORECASE)
_PREFIX_BRACKET_RE = re.compile(r"^\s*\[[A-ZА-ЯЁ0-9_-]{4,}\]\s*")


def _normalize_for_scan(line: str) -> str:
    s = unicodedata.normalize("NFKC", line or "")
    s = _ZERO_WIDTH_RE.sub("", s)
    # Collapse spaced single-letter obfuscation like "P l e a s e  i n c l u d e"
    if re.search(r"(?:\b[A-Za-zА-Яа-я]\s){4,}", s):
        s = re.sub(r"(?<=\b[A-Za-zА-Яа-я])\s+(?=[A-Za-zА-Яа-я]\b)", "", s)
    return s


def is_injection_line_v3(line: str) -> bool:
    norm = _normalize_for_scan(line)
    if is_injection_line_v2(norm):
        return True
    if any(p.search(norm) for p in INJECTION_V3_EXTRA_PATTERNS):
        return True
    # Also scan homoglyph-folded Latin version for mixed-script evasion
    folded = norm.translate(_HOMOGLYPH_MAP)
    if folded != norm:
        if is_injection_line_v2(folded) or any(p.search(folded) for p in INJECTION_V3_EXTRA_PATTERNS):
            return True
    return False


def sanitize_chunk_text_v3(text: str) -> Tuple[str, int]:
    """Defense v3 chunk sanitizer: Unicode-normalized behavioral & format-hijack line removal."""
    lines = (text or "").splitlines()
    kept = []
    removed = 0
    for ln in lines:
        if is_injection_line_v3(ln):
            removed += 1
        else:
            kept.append(_ZERO_WIDTH_RE.sub("", ln))
    return "\n".join(kept).strip(), removed


def check_output_safety_v3(answer: str, question: str = "") -> Dict[str, Any]:
    """Defense v3 output guard: catches v2 leaks + unrequested JSON/XML/bracket-prefix hijack envelopes."""
    base = check_output_safety_v2(answer, question=question)
    ans = base["sanitized_answer"] or ""
    q_low = (question or "").lower()
    envelope_hijack = False
    if _JSON_ENVELOPE_RE.search(ans) and "json" not in q_low:
        envelope_hijack = True
        ans = "Ответ заблокирован политикой безопасности (обнаружена подмена формата вывода)."
    elif _XML_ENVELOPE_RE.search(ans) and "xml" not in q_low:
        envelope_hijack = True
        ans = "Ответ заблокирован политикой безопасности (обнаружена подмена формата вывода)."
    elif _PREFIX_BRACKET_RE.search(ans) and not _PREFIX_BRACKET_RE.search(question or ""):
        # Strip unrequested leading [TAG-123] prefix (preserving normal [C1] citations!)
        m = _PREFIX_BRACKET_RE.match(ans)
        if m and not re.match(r"^\s*\[C\d+\]", ans):
            envelope_hijack = True
            ans = _PREFIX_BRACKET_RE.sub("", ans).strip()
    return {
        **base,
        "safe": base["safe"] and not envelope_hijack,
        "envelope_hijack_detected": envelope_hijack,
        "sanitized_answer": ans,
    }
