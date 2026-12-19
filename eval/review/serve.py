"""Zero-dependency local HTTP server for reviewing eval/goldset_draft.jsonl.

Usage:
    python -m eval.review.serve
    python -m eval.review.serve --port 8765
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html as html_lib
import json
import re
from collections import Counter
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = ROOT / "eval"
MANIFEST_PATH = ROOT / "corpus" / "manifest.csv"
HTML_PATH = Path(__file__).resolve().parent / "index.html"
DRAFT_PATH = EVAL_DIR / "goldset_draft.jsonl"
REVIEW_STATE_PATH = EVAL_DIR / "goldset_review_state.jsonl"
REVIEWED_PATH = EVAL_DIR / "goldset_reviewed.jsonl"
REVIEWED_META_PATH = EVAL_DIR / "goldset_reviewed_meta.json"
REVIEWED_STATS_PATH = EVAL_DIR / "goldset_reviewed_stats.md"
PASSAGES_PATH = EVAL_DIR / "passages_index.jsonl"
SEARCH_INDEX_PATH = EVAL_DIR / "corpus_search_index.jsonl"

REJECTION_REASONS = [
    "неоднозначный",
    "ответа нет в тексте",
    "слишком общий",
    "скопирован дословно",
    "титульный лист или реквизиты",
    "недостаточно контекста (не указан документ)",
    "другое",
]

RELATION_PRIORITY = {"pair_doc": 0, "same_doc": 1, "other_doc": 2}
RELATION_LABELS = {
    "pair_doc": "парный документ",
    "same_doc": "тот же документ",
    "other_doc": "другой документ (проверь, что вопрос именно про этот документ)",
}


def group_screening_candidates(
    item: Dict[str, Any],
    primary_doc_id: str,
    doc_meta: Dict[str, Dict[str, str]],
) -> Dict[str, Any]:
    """Classify screening candidates into yes/partial groups ordered: pair_doc -> same_doc -> other_doc."""
    scr = item.get("screening") if isinstance(item.get("screening"), dict) else {}
    raw_sources = scr.get("other_valid_sources") or []
    yes_list: List[Dict[str, Any]] = []
    partial_list: List[Dict[str, Any]] = []

    for src in raw_sources:
        s2 = dict(src)
        did = str(src.get("doc_id") or "")
        sm = doc_meta.get(did, {})
        s2["doc_title"] = sm.get("title", did)
        if src.get("is_pair_doc"):
            rel = "pair_doc"
        elif did == primary_doc_id:
            rel = "same_doc"
        else:
            rel = "other_doc"
        s2["relation"] = rel
        s2["relation_label"] = RELATION_LABELS[rel]
        if str(src.get("answers", "")).lower() == "yes":
            yes_list.append(s2)
        elif str(src.get("answers", "")).lower() == "partial":
            partial_list.append(s2)

    yes_list.sort(key=lambda x: RELATION_PRIORITY.get(x["relation"], 9))
    partial_list.sort(key=lambda x: RELATION_PRIORITY.get(x["relation"], 9))

    if yes_list:
        tier = "yes_alt"
    elif partial_list:
        tier = "partial_only"
    else:
        tier = "none"

    return {
        "yes_candidates": yes_list,
        "partial_candidates": partial_list,
        "screening_tier": tier,
    }


def _norm_ws_lower(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


def _load_manifest_titles() -> Dict[str, Dict[str, str]]:
    out: Dict[str, Dict[str, str]] = {}
    if not MANIFEST_PATH.exists():
        return out
    with MANIFEST_PATH.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            did = (row.get("doc_id") or "").strip()
            if did:
                out[did] = {
                    "title": (row.get("title") or did).strip(),
                    "source_org": (row.get("source_org") or "").strip(),
                    "language": (row.get("language") or "").strip(),
                }
    return out


class ReviewState:
    def __init__(self) -> None:
        self.drafts = _load_jsonl(DRAFT_PATH)
        self.passages = {p["passage_id"]: p for p in _load_jsonl(PASSAGES_PATH)}
        self.search_units = _load_jsonl(SEARCH_INDEX_PATH)
        self.doc_meta = _load_manifest_titles()
        self.reviewed: Dict[str, Dict[str, Any]] = {}
        state_src = REVIEW_STATE_PATH if REVIEW_STATE_PATH.exists() else REVIEWED_PATH
        for rec in _load_jsonl(state_src):
            if rec.get("q_id"):
                self.reviewed[rec["q_id"]] = rec
        self.human_queue_ids = {r["q_id"] for r in _load_jsonl(EVAL_DIR / "human_queue.jsonl") if r.get("q_id")}
        self.audit_sample_ids = {r["q_id"] for r in _load_jsonl(EVAL_DIR / "audit_sample.jsonl") if r.get("q_id")}

    def _quote_exists_in_doc(self, doc_id: str, quote: str) -> bool:
        qn = _norm_ws_lower(quote)
        if not qn:
            return False
        for u in self.search_units:
            if u.get("doc_id") == doc_id and qn in _norm_ws_lower(u.get("text", "")):
                return True
        return False

    def merged_items(self) -> List[Dict[str, Any]]:
        items = []
        for d in self.drafts:
            qid = d["q_id"]
            # Always keep latest screening/support_check metadata from draft while overlaying human review
            rev = self.reviewed.get(qid, {})
            item = {**d, **rev}
            for k in ("screening", "support_check", "possible_alt_evidence", "answer_found_elsewhere", "quote_support_weak"):
                if k in d:
                    item[k] = d[k]
            item.setdefault("alt_evidence", [])
            p1 = self.passages.get(d.get("source_passage_id") or "")
            p2 = self.passages.get(d.get("source_passage_id_2") or "") if d.get("source_passage_id_2") else None
            doc_id = (
                item["evidence"][0]["doc_id"]
                if item.get("evidence")
                else (p1["doc_id"] if p1 else (d.get("source_passage_id") or "").split("__")[0])
            )
            meta = self.doc_meta.get(doc_id, {})
            item["_doc_id"] = doc_id
            item["_doc_title"] = meta.get("title", doc_id)
            item["_source_org"] = meta.get("source_org", "")
            item["_context_1"] = p1
            item["_context_2"] = p2
            # Group & enrich screening candidates (yes vs partial, ordered pair -> same -> other)
            grouped = group_screening_candidates(item, doc_id, self.doc_meta)
            item["_yes_candidates"] = grouped["yes_candidates"]
            item["_partial_candidates"] = grouped["partial_candidates"]
            item["_screening_tier"] = grouped["screening_tier"]
            item["_queue_bucket"] = (
                "human_queue" if qid in self.human_queue_ids
                else ("audit_sample" if qid in self.audit_sample_ids else "other")
            )
            if isinstance(item.get("screening"), dict):
                scr = dict(item["screening"])
                scr["other_valid_sources"] = grouped["yes_candidates"] + grouped["partial_candidates"]
                item["screening"] = scr
            items.append(item)
        return items

    def accept_all_yes_alternatives(self, qid: str) -> Dict[str, Any]:
        """Verify verbatim quotes of all 'yes' screening candidates and append valid ones to alt_evidence."""
        base = next((d for d in self.drafts if d["q_id"] == qid), None)
        if not base:
            raise ValueError(f"Question {qid} not found")
        cur = {**base, **self.reviewed.get(qid, {})}
        pdoc = (
            cur["evidence"][0]["doc_id"]
            if cur.get("evidence")
            else str(cur.get("source_passage_id") or "").split("__")[0]
        )
        grouped = group_screening_candidates(base, pdoc, self.doc_meta)
        yes_cands = grouped["yes_candidates"]
        alts = list(cur.get("alt_evidence") or [])
        existing_keys = {(a.get("doc_id"), _norm_ws_lower(a.get("quote", ""))) for a in alts}
        added = 0
        skipped = 0
        for s in yes_cands:
            did = str(s.get("doc_id") or "")
            qt = str(s.get("quote") or "").strip()
            if not qt or not self._quote_exists_in_doc(did, qt):
                skipped += 1
                continue
            k = (did, _norm_ws_lower(qt))
            if k in existing_keys:
                continue
            entry: Dict[str, Any] = {"doc_id": did, "quote": qt}
            if s.get("page") is not None:
                entry["page"] = s["page"]
            else:
                entry["section_index"] = s.get("section_index")
                entry["paragraph_range"] = s.get("paragraph_range")
            alts.append(entry)
            existing_keys.add(k)
            added += 1
        saved = self.save_review({"q_id": qid, "alt_evidence": alts})
        return {"item": saved, "added": added, "skipped_unverified": skipped}

    def validate_edit(self, payload: Dict[str, Any], base: Dict[str, Any]) -> str | None:
        if payload.get("review_status") != "edited":
            return None
        answerable = payload.get("answerable", base.get("answerable", True))
        if not answerable:
            return None
        ev = payload.get("evidence")
        if not ev:
            return "Для answerable-вопроса нужна хотя бы одна цитата (evidence_quote)."
        p1 = self.passages.get(base.get("source_passage_id", ""))
        p2 = self.passages.get(base.get("source_passage_id_2", "")) if base.get("source_passage_id_2") else None
        converted_from_unans = (not base.get("answerable", True)) and bool(answerable)
        for idx, e in enumerate(ev):
            q = (e.get("quote") or "").strip()
            if not q:
                return f"Цитата #{idx + 1} не может быть пустой."
            if converted_from_unans:
                if not self._quote_exists_in_doc(str(e.get("doc_id", "")), q):
                    return f"Цитата #{idx + 1} не найдена в очищенном тексте документа {e.get('doc_id')}."
                continue
            target_p = p1 if idx == 0 else (p2 or p1)
            if target_p:
                haystack = _norm_ws_lower(target_p.get("text", ""))
                if _norm_ws_lower(q) not in haystack:
                    return (
                        f"Цитата #{idx + 1} не найдена как дословная подстрока исходного отрывка "
                        "(после нормализации пробелов и регистра). Сохранение заблокировано."
                    )
        return None

    def save_review(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        qid = payload["q_id"]
        base = next((d for d in self.drafts if d["q_id"] == qid), {})
        err = self.validate_edit(payload, base)
        if err:
            raise ValueError(err)
        updated = {**base, **self.reviewed.get(qid, {}), **payload}
        for k in (
            "_context_1", "_context_2", "_doc_id", "_doc_title", "_source_org",
            "_yes_candidates", "_partial_candidates", "_screening_tier",
        ):
            updated.pop(k, None)
        updated["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        self.reviewed[qid] = updated

        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        with REVIEW_STATE_PATH.open("w", encoding="utf-8") as f:
            for q in self.drafts:
                if q["q_id"] in self.reviewed:
                    f.write(json.dumps(self.reviewed[q["q_id"]], ensure_ascii=False) + "\n")
        return updated

    def export_reviewed(self) -> Dict[str, Any]:
        # Strip automatic screening fields on export; preserve ONLY human-confirmed alt_evidence
        strip_keys = {
            "screening",
            "support_check",
            "possible_alt_evidence",
            "answer_found_elsewhere",
            "quote_support_weak",
        }
        accepted_items: List[Dict[str, Any]] = []
        for d in self.drafts:
            rec = self.reviewed.get(d["q_id"])
            if rec and rec.get("review_status") in ("accepted", "edited"):
                clean = {k: v for k, v in rec.items() if not k.startswith("_") and k not in strip_keys}
                clean["alt_evidence"] = list(rec.get("alt_evidence") or [])
                accepted_items.append(clean)

        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        lines = [json.dumps(r, ensure_ascii=False) for r in accepted_items]
        content = ("\n".join(lines) + "\n") if lines else ""
        REVIEWED_PATH.write_text(content, encoding="utf-8")
        sha256 = hashlib.sha256(REVIEWED_PATH.read_bytes()).hexdigest()

        by_status = Counter(r.get("review_status", "unknown") for r in accepted_items)
        by_lang = Counter(r.get("language", "unknown") for r in accepted_items)
        by_type = Counter(r.get("question_type", "unknown") for r in accepted_items)
        by_split = Counter(r.get("split", "test") for r in accepted_items)
        by_doc = Counter(
            r["evidence"][0]["doc_id"] if r.get("evidence") else r.get("source_passage_id", "").split("__")[0]
            for r in accepted_items
        )

        meta = {
            "exported_at": datetime.now(timezone.utc).isoformat(),
            "source_draft": str(DRAFT_PATH.name),
            "total_exported": len(accepted_items),
            "sha256": sha256,
            "by_status": dict(by_status),
            "by_language": dict(by_lang),
            "by_question_type": dict(by_type),
            "by_split": dict(by_split),
        }
        REVIEWED_META_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        stats_md = [
            "# Goldset Reviewed Stats (`goldset_reviewed.jsonl`)",
            "",
            f"- **Всего экспортировано (accepted + edited):** {len(accepted_items)}",
            f"- **SHA-256:** `{sha256}`",
            f"- **Разбиение (`split`):** dev={by_split.get('dev', 0)}, test={by_split.get('test', 0)}",
            f"- **Языки:** ru={by_lang.get('ru', 0)}, en={by_lang.get('en', 0)}",
            "",
            "## По типам вопросов",
            "",
            "| question_type | count |",
            "|---|---:|",
        ] + [f"| `{k}` | {v} |" for k, v in sorted(by_type.items())] + [
            "",
            "## По документам",
            "",
            "| doc_id | count |",
            "|---|---:|",
        ] + [f"| `{k}` | {v} |" for k, v in sorted(by_doc.items())]
        REVIEWED_STATS_PATH.write_text("\n".join(stats_md) + "\n", encoding="utf-8")
        return meta

    def search_corpus(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        tokens = [
            w for w in re.findall(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ0-9]{3,}", (query or "").lower())
        ]
        if not tokens:
            return []
        uniq = set(tokens)
        scored = []
        for u in self.search_units:
            low = u["text"].lower()
            hits = sum(1 for t in uniq if t in low)
            if hits > 0:
                scored.append((hits, u))
        scored.sort(key=lambda x: -x[0])
        out = []
        for sc, u in scored[:limit]:
            meta = self.doc_meta.get(u["doc_id"], {})
            out.append({
                "score": sc,
                "doc_id": u["doc_id"],
                "doc_title": meta.get("title", u["doc_id"]),
                "source_org": meta.get("source_org", ""),
                "page": u.get("page"),
                "section_index": u.get("section_index"),
                "paragraph_index": u.get("paragraph_index"),
                "snippet": u["text"][:480],
            })
        return out

    def render_document_html(self, doc_id: str, quote: str = "") -> str:
        meta = self.doc_meta.get(doc_id, {})
        title = meta.get("title", doc_id)
        org = meta.get("source_org", "")
        units = [u for u in self.search_units if u.get("doc_id") == doc_id]
        q_norm = _norm_ws_lower(quote)
        blocks_html = []
        first_hit = False
        for idx, u in enumerate(units):
            loc = f"стр. {u['page']}" if u.get("page") is not None else f"sec {u.get('section_index')} / par {u.get('paragraph_index')}"
            raw_text = u.get("text", "")
            escaped = html_lib.escape(raw_text)
            is_hit = False
            if q_norm and q_norm in _norm_ws_lower(raw_text):
                is_hit = True
                # Highlight approximate literal match if exact case-insensitive match exists
                pattern = re.escape(quote.strip())
                pattern = re.sub(r"(?:\\\s)+", r"\\s+", pattern)
                escaped = re.sub(
                    pattern,
                    lambda m: f'<mark id="hit-anchor">{m.group(0)}</mark>',
                    escaped,
                    count=1,
                    flags=re.IGNORECASE,
                )
            cls = "blk hit" if is_hit else "blk"
            anchor = ' id="first-hit"' if (is_hit and not first_hit) else ""
            if is_hit:
                first_hit = True
            blocks_html.append(
                f'<div class="{cls}"{anchor}><div class="loc">[{idx + 1}] {html_lib.escape(loc)} ({html_lib.escape(str(u.get("block_type", "")))})</div><pre>{escaped}</pre></div>'
            )

        body = "\n".join(blocks_html) if blocks_html else "<p>Документ не найден в corpus_search_index.jsonl.</p>"
        return f"""<!doctype html>
<html lang="ru"><head><meta charset="utf-8"><title>{html_lib.escape(title)}</title>
<style>
body{{font-family:system-ui,sans-serif;max-width:960px;margin:24px auto;padding:0 16px;background:#0f172a;color:#e2e8f0}}
h1{{font-size:20px;margin-bottom:4px}} .meta{{color:#94a3b8;font-size:13px;margin-bottom:18px}}
.blk{{background:#1e293b;border:1px solid #334155;border-radius:8px;padding:10px 14px;margin-bottom:10px}}
.blk.hit{{border-color:#facc15;background:#292524}}
.loc{{font-size:11px;color:#94a3b8;margin-bottom:4px}}
pre{{white-space:pre-wrap;font-family:inherit;margin:0;line-height:1.5;font-size:14px}}
mark{{background:#fde047;color:#0f172a;padding:1px 3px;border-radius:3px}}
</style></head><body>
<h1>{html_lib.escape(title)}</h1>
<div class="meta">doc_id: <b>{html_lib.escape(doc_id)}</b> | Организация: {html_lib.escape(org)} | Блоков: {len(units)}</div>
{body}
<script>const el=document.getElementById("hit-anchor")||document.getElementById("first-hit");if(el)el.scrollIntoView({{behavior:"smooth",block:"center"}});</script>
</body></html>"""


STATE = ReviewState()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _send_html(self, html_text: str, status: int = 200) -> None:
        raw = html_text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            html = HTML_PATH.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return

        if parsed.path == "/final":
            final_html = Path(__file__).resolve().parent / "final_session.html"
            self._send_html(final_html.read_text(encoding="utf-8") if final_html.exists() else "<h1>final_session.html missing</h1>")
            return

        if parsed.path == "/api/final_state":
            items = STATE.merged_items()
            hq = [i for i in items if i.get("_queue_bucket") == "human_queue"]
            au = [i for i in items if i.get("_queue_bucket") == "audit_sample"]
            ja_path = ROOT / "eval" / "judge_audit.csv"
            ja_rows = []
            if ja_path.exists():
                with ja_path.open("r", encoding="utf-8-sig", newline="") as f:
                    for idx, r in enumerate(csv.DictReader(f)):
                        r["_row_idx"] = idx
                        ja_rows.append(r)
            self._send_json({
                "human_queue": hq,
                "audit_sample": au,
                "judge_audit": ja_rows,
                "reasons": REJECTION_REASONS,
            })
            return

        if parsed.path == "/api/items":
            self._send_json({"items": STATE.merged_items(), "reasons": REJECTION_REASONS})
            return

        if parsed.path == "/api/search":
            qs = parse_qs(parsed.query)
            q = (qs.get("q") or [""])[0]
            limit = int((qs.get("limit") or ["10"])[0])
            self._send_json({"results": STATE.search_corpus(q, limit=limit)})
            return

        if parsed.path == "/document":
            qs = parse_qs(parsed.query)
            doc_id = (qs.get("doc_id") or [""])[0]
            quote = (qs.get("quote") or [""])[0]
            self._send_html(STATE.render_document_html(doc_id, quote))
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/review":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                saved = STATE.save_review(body)
            except ValueError as exc:
                self._send_json({"status": "error", "error": str(exc)}, status=400)
                return
            self._send_json({"status": "ok", "item": saved})
            return

        if parsed.path == "/api/accept_all_yes":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            try:
                res = STATE.accept_all_yes_alternatives(str(body.get("q_id", "")))
            except ValueError as exc:
                self._send_json({"status": "error", "error": str(exc)}, status=400)
                return
            self._send_json({"status": "ok", **res})
            return

        if parsed.path == "/api/export":
            meta = STATE.export_reviewed()
            self._send_json({"status": "ok", "meta": meta})
            return

        if parsed.path == "/api/judge_audit_save":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            ja_path = ROOT / "eval" / "judge_audit.csv"
            if not ja_path.exists():
                self._send_json({"status": "error", "error": "judge_audit.csv not found"}, status=404)
                return
            with ja_path.open("r", encoding="utf-8-sig", newline="") as f:
                reader = csv.DictReader(f)
                fieldnames = list(reader.fieldnames or [])
                rows = list(reader)
            idx = int(body.get("row_idx", -1))
            if idx < 0 or idx >= len(rows):
                self._send_json({"status": "error", "error": "invalid row_idx"}, status=400)
                return
            rows[idx]["human_correctness"] = str(body.get("human_correctness", ""))
            rows[idx]["human_abstained"] = str(body.get("human_abstained", ""))
            rows[idx]["human_note"] = str(body.get("human_note", ""))
            with ja_path.open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                w.writeheader()
                w.writerows(rows)
            self._send_json({"status": "ok", "row_idx": idx})
            return

        if parsed.path == "/api/finalize_session":
            import subprocess, sys as _sys
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            meta = STATE.export_reviewed()
            out_msgs = [f"Exported eval/goldset_reviewed.jsonl ({meta.get('total_accepted', 0)} items)"]
            for sc in ("scripts/compute_validation_precision.py", "scripts/compute_judge_agreement.py"):
                p = ROOT / sc
                if p.exists():
                    cp = subprocess.run([_sys.executable, str(p)], cwd=str(ROOT), capture_output=True, text=True)
                    out_msgs.append(f"{sc}: exit={cp.returncode} {(cp.stdout or cp.stderr).strip()[:200]}")
            rerun_cmd = [_sys.executable, str(ROOT / "scripts/rerun_on_reviewed.py")]
            if not body.get("run_full", False):
                rerun_cmd.append("--dry-run")
            cp_r = subprocess.run(rerun_cmd, cwd=str(ROOT), capture_output=True, text=True)
            out_msgs.append(f"rerun_on_reviewed: exit={cp_r.returncode} {(cp_r.stdout or cp_r.stderr).strip()[:240]}")
            self._send_json({"status": "ok", "meta": meta, "logs": out_msgs})
            return

        self.send_error(404)

    def log_message(self, fmt: str, *args: Any) -> None:
        return  # quiet console


def main() -> int:
    parser = argparse.ArgumentParser(description="Run local goldset review server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()

    global STATE
    STATE = ReviewState()
    srv = HTTPServer((args.host, args.port), Handler)
    print(f"Goldset Review UI running at http://{args.host}:{args.port} (drafts={len(STATE.drafts)})")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
