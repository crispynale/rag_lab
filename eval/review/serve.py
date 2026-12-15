"""Zero-dependency local HTTP server for reviewing eval/goldset_draft.jsonl.

Usage:
    python -m eval.review.serve
    python -m eval.review.serve --port 8765
"""

from __future__ import annotations

import argparse
import json
import re
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any, Dict, List
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent.parent
EVAL_DIR = ROOT / "eval"
HTML_PATH = Path(__file__).resolve().parent / "index.html"
DRAFT_PATH = EVAL_DIR / "goldset_draft.jsonl"
REVIEWED_PATH = EVAL_DIR / "goldset_reviewed.jsonl"
PASSAGES_PATH = EVAL_DIR / "passages_index.jsonl"
SEARCH_INDEX_PATH = EVAL_DIR / "corpus_search_index.jsonl"


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                out.append(json.loads(ln))
    return out


class ReviewState:
    def __init__(self) -> None:
        self.drafts = _load_jsonl(DRAFT_PATH)
        self.passages = {p["passage_id"]: p for p in _load_jsonl(PASSAGES_PATH)}
        self.search_units = _load_jsonl(SEARCH_INDEX_PATH)
        self.reviewed: Dict[str, Dict[str, Any]] = {}
        for rec in _load_jsonl(REVIEWED_PATH):
            if rec.get("q_id"):
                self.reviewed[rec["q_id"]] = rec

    def merged_items(self) -> List[Dict[str, Any]]:
        items = []
        for d in self.drafts:
            qid = d["q_id"]
            item = dict(self.reviewed.get(qid, d))
            p1 = self.passages.get(d.get("source_passage_id", ""))
            p2 = self.passages.get(d.get("source_passage_id_2", "")) if d.get("source_passage_id_2") else None
            item["_context_1"] = p1
            item["_context_2"] = p2
            items.append(item)
        return items

    def save_review(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        qid = payload["q_id"]
        base = next((d for d in self.drafts if d["q_id"] == qid), {})
        updated = {**base, **self.reviewed.get(qid, {}), **payload}
        updated.pop("_context_1", None)
        updated.pop("_context_2", None)
        updated["reviewed_at"] = datetime.now(timezone.utc).isoformat()
        self.reviewed[qid] = updated

        EVAL_DIR.mkdir(parents=True, exist_ok=True)
        with REVIEWED_PATH.open("w", encoding="utf-8") as f:
            for q in self.drafts:
                if q["q_id"] in self.reviewed:
                    f.write(json.dumps(self.reviewed[q["q_id"]], ensure_ascii=False) + "\n")
        return updated

    def search_corpus(self, query: str, limit: int = 15) -> List[Dict[str, Any]]:
        tokens = [
            w for w in re.findall(r"[a-zA-Zа-яёА-ЯЁәіңғүұқөһӘІҢҒҮҰҚӨҺ0-9]{3,}", (query or "").lower())
        ]
        if not tokens:
            return []
        scored = []
        for u in self.search_units:
            low = u["text"].lower()
            hits = sum(1 for t in set(tokens) if t in low)
            if hits > 0:
                scored.append((hits, u))
        scored.sort(key=lambda x: -x[0])
        return [
            {
                "score": sc,
                "doc_id": u["doc_id"],
                "page": u.get("page"),
                "section_index": u.get("section_index"),
                "paragraph_index": u.get("paragraph_index"),
                "snippet": u["text"][:450],
            }
            for sc, u in scored[:limit]
        ]


STATE = ReviewState()


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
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

        if parsed.path == "/api/items":
            self._send_json({"items": STATE.merged_items()})
            return

        if parsed.path == "/api/search":
            qs = parse_qs(parsed.query)
            q = (qs.get("q") or [""])[0]
            self._send_json({"results": STATE.search_corpus(q)})
            return

        self.send_error(404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/review":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length).decode("utf-8"))
            saved = STATE.save_review(body)
            self._send_json({"status": "ok", "item": saved})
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
