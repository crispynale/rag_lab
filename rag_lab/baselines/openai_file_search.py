"""OpenAI Responses API + file_search cloud baseline with guaranteed vector store cleanup.

Usage:
    # Debug run on smoke_goldset.jsonl:
    .venv\\Scripts\\python.exe -m rag_lab.baselines.openai_file_search --goldset eval/smoke_goldset.jsonl --exp-id debug_openai_file_search_smoke

    # Formal run on reviewed goldset (split=test):
    .venv\\Scripts\\python.exe -m rag_lab.baselines.openai_file_search --goldset eval/goldset_reviewed.jsonl --split test --exp-id openai_file_search_test
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.eval.metrics import aggregate_metrics, evaluate_single_question
from rag_lab.ingest.chunkers import TokenCounter
from rag_lab.secrets import get_openai_key_with_source


def _local_chunk_token_stats(ingest_run_id: str = "c22_pymupdf_text_recursive_400_60_t0") -> Dict[str, Any]:
    p = ROOT / "data" / "chunks" / ingest_run_id / "chunks.jsonl"
    if not p.exists():
        return {}
    lens = [json.loads(ln)["n_tokens"] for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lens:
        return {}
    lens.sort()
    return {
        "reference_ingest_run": ingest_run_id,
        "n_chunks": len(lens),
        "mean_tokens_e5": round(sum(lens) / len(lens), 1),
        "median_tokens_e5": lens[len(lens) // 2],
        "max_tokens_e5": max(lens),
    }


def _load_active_docs(manifest_path: Path, raw_dir: Path) -> List[Tuple[str, Path]]:
    docs: List[Tuple[str, Path]] = []
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if (row.get("status") or "").strip().lower() != "active":
                continue
            did = row["doc_id"].strip()
            fmt = (row.get("format") or "pdf").strip().lower()
            fp = raw_dir / f"{did}.{fmt}"
            if fp.exists():
                docs.append((did, fp))
    return docs


def _load_questions(goldset_path: Path, split: str) -> Tuple[List[Dict[str, Any]], str]:
    raw = goldset_path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    qs = []
    for ln in raw.decode("utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if split != "all" and rec.get("split", "test") != split:
            continue
        qs.append(rec)
    return qs, sha


def _extract_file_search_results(resp: Any) -> List[Dict[str, Any]]:
    """Extract file_search_call.results from OpenAI Responses API output."""
    out: List[Dict[str, Any]] = []
    output_items = getattr(resp, "output", None) or []
    for item in output_items:
        itype = getattr(item, "type", None) or (item.get("type") if isinstance(item, dict) else None)
        if itype != "file_search_call":
            continue
        results = getattr(item, "results", None)
        if results is None and isinstance(item, dict):
            results = item.get("results")
        if not results:
            continue
        for r in results:
            if isinstance(r, dict):
                out.append({
                    "file_id": r.get("file_id", ""),
                    "filename": r.get("filename", ""),
                    "score": float(r.get("score", 0.0) or 0.0),
                    "text": r.get("text", "") or "",
                })
            else:
                out.append({
                    "file_id": getattr(r, "file_id", "") or "",
                    "filename": getattr(r, "filename", "") or "",
                    "score": float(getattr(r, "score", 0.0) or 0.0),
                    "text": getattr(r, "text", "") or "",
                })
    return out


def run_openai_file_search(
    goldset_path: Path,
    exp_id: str,
    model: str = "gpt-6-luna",
    split: str = "all",
    max_num_results: int = 20,
    max_cost_usd: float = 1.0,
    in_price_per_1m: float = 0.10,
    out_price_per_1m: float = 0.50,
    seed: int = 42,
) -> Dict[str, Any]:
    gpath = goldset_path if goldset_path.is_absolute() else (ROOT / goldset_path)
    questions, goldset_sha = _load_questions(gpath, split=split)
    if not questions:
        raise ValueError(f"No questions loaded from {gpath} (split={split})")

    # Pre-flight conservative cost estimate: ~4000 input tokens + 80 output tokens per query
    est_preflight_usd = len(questions) * (4000 / 1_000_000 * in_price_per_1m + 80 / 1_000_000 * out_price_per_1m)
    assert_budget_available(est_preflight_usd)
    print(f"Pre-flight cost estimate for {len(questions)} queries: ~${est_preflight_usd:.4f} (limit=${max_cost_usd:.2f})", flush=True)
    if est_preflight_usd > max_cost_usd:
        raise RuntimeError(
            f"Pre-flight estimated cost ${est_preflight_usd:.4f} exceeds max_cost_usd=${max_cost_usd:.2f}. Aborting."
        )

    api_key, key_source = get_openai_key_with_source()
    print(f"ключ найден: {'да' if api_key else 'нет'}, источник: {key_source}", flush=True)
    if not api_key:
        raise RuntimeError("OpenAI API key not found via rag_lab/secrets.py")

    from openai import OpenAI  # type: ignore

    client = OpenAI(api_key=api_key)
    docs = _load_active_docs(ROOT / "corpus" / "manifest.csv", ROOT / "corpus" / "raw")
    print(f"Uploading {len(docs)} active documents to temporary OpenAI Vector Store...", flush=True)

    vs_id: Optional[str] = None
    uploaded_file_ids: List[str] = []
    file_id_to_doc: Dict[str, str] = {}
    filename_to_doc: Dict[str, str] = {}
    cleanup_info: Dict[str, Any] = {
        "vector_store_id": None,
        "vector_store_deleted": False,
        "uploaded_files_count": 0,
        "files_deleted_count": 0,
        "cleanup_errors": [],
    }

    out_dir = ROOT / "results" / exp_id
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = out_dir / "traces.jsonl"

    total_in_tok = 0
    total_out_tok = 0
    latencies_ms: List[float] = []
    per_q: List[Dict[str, Any]] = []
    stopped_by_budget = False

    try:
        vs = client.vector_stores.create(name=f"rag_lab_tmp_{exp_id}_{int(time.time())}")
        vs_id = vs.id
        cleanup_info["vector_store_id"] = vs_id
        print(f"Created temporary vector store: {vs_id}", flush=True)

        # Upload each file individually so we have exact file_id -> doc_id mapping
        for did, fp in docs:
            with fp.open("rb") as f:
                up = client.files.create(file=(fp.name, f), purpose="assistants")
            uploaded_file_ids.append(up.id)
            file_id_to_doc[up.id] = did
            filename_to_doc[fp.name.lower()] = did
            filename_to_doc[fp.stem.lower()] = did
        cleanup_info["uploaded_files_count"] = len(uploaded_file_ids)

        # Attach batch and wait for indexing
        batch = client.vector_stores.file_batches.create_and_poll(
            vector_store_id=vs_id,
            file_ids=uploaded_file_ids,
        )
        print(
            f"Vector store indexed: status={batch.status}, "
            f"completed={batch.file_counts.completed}, failed={batch.file_counts.failed}",
            flush=True,
        )

        with trace_path.open("w", encoding="utf-8") as tf:
            for q in questions:
                cur_cost = (total_in_tok / 1_000_000) * in_price_per_1m + (total_out_tok / 1_000_000) * out_price_per_1m
                if cur_cost >= max_cost_usd:
                    stopped_by_budget = True
                    print(f"[BUDGET] Reached ${cur_cost:.4f} >= ${max_cost_usd:.2f}; stopping.", flush=True)
                    break

                t0 = time.perf_counter()
                req_kwargs: Dict[str, Any] = {
                    "model": model,
                    "input": f"Search the uploaded documents for: {q['question']}\nReply with 'OK' after calling file_search.",
                    "tools": [
                        {
                            "type": "file_search",
                            "vector_store_ids": [vs_id],
                            "max_num_results": max_num_results,
                        }
                    ],
                    "tool_choice": {"type": "file_search"},
                    "include": ["file_search_call.results"],
                    "max_output_tokens": 64,
                }
                if model.lower().startswith(("gpt-5", "gpt-6", "o1", "o3", "o4")):
                    req_kwargs["reasoning"] = {"effort": "low"}

                resp = client.responses.create(**req_kwargs)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                latencies_ms.append(elapsed_ms)

                usage = getattr(resp, "usage", None)
                in_t = int(getattr(usage, "input_tokens", 0) or 0)
                out_t = int(getattr(usage, "output_tokens", 0) or 0)
                total_in_tok += in_t
                total_out_tok += out_t

                raw_results = _extract_file_search_results(resp)
                hits: List[Dict[str, Any]] = []
                chunk_by_id: Dict[str, Dict[str, Any]] = {}
                for rank, rr in enumerate(raw_results, start=1):
                    fid = rr["file_id"]
                    fname = rr["filename"]
                    did = (
                        file_id_to_doc.get(fid)
                        or filename_to_doc.get(fname.lower())
                        or filename_to_doc.get(Path(fname).stem.lower())
                        or Path(fname).stem
                    )
                    cid = f"fs_{q['q_id']}_{rank:02d}"
                    chunk_by_id[cid] = {
                        "chunk_id": cid,
                        "doc_id": did,
                        "text": rr["text"],
                        "page_start": None,
                        "page_end": None,
                    }
                    hits.append({
                        "chunk_id": cid,
                        "doc_id": did,
                        "rank": rank,
                        "score": rr["score"],
                        "source": "openai_file_search",
                        "filename": fname,
                    })

                per_q.append(evaluate_single_question(q, hits, chunk_by_id))
                tf.write(
                    json.dumps(
                        {
                            "q_id": q["q_id"],
                            "query": q["question"],
                            "elapsed_ms": elapsed_ms,
                            "input_tokens": in_t,
                            "output_tokens": out_t,
                            "n_results": len(raw_results),
                            "results": [
                                {"rank": h["rank"], "doc_id": h["doc_id"], "filename": h["filename"], "score": h["score"], "text": chunk_by_id[h["chunk_id"]]["text"][:400], "full_text": chunk_by_id[h["chunk_id"]]["text"]}
                                for h in hits
                            ],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
    finally:
        # Guaranteed cleanup of temporary vector store & uploaded files
        if vs_id:
            try:
                del_vs = client.vector_stores.delete(vs_id)
                cleanup_info["vector_store_deleted"] = bool(getattr(del_vs, "deleted", True))
                print(f"Cleanup: deleted vector store {vs_id} -> {cleanup_info['vector_store_deleted']}", flush=True)
            except Exception as exc:
                cleanup_info["cleanup_errors"].append(f"vs_delete:{type(exc).__name__}:{exc}")
        deleted_files = 0
        for fid in uploaded_file_ids:
            try:
                client.files.delete(fid)
                deleted_files += 1
            except Exception as exc:
                cleanup_info["cleanup_errors"].append(f"file_delete:{fid}:{type(exc).__name__}")
        cleanup_info["files_deleted_count"] = deleted_files
        print(f"Cleanup: deleted {deleted_files}/{len(uploaded_file_ids)} uploaded files", flush=True)

    est_cost = (total_in_tok / 1_000_000) * in_price_per_1m + (total_out_tok / 1_000_000) * out_price_per_1m
    log_api_cost(
        phase="B",
        script="rag_lab/baselines/openai_file_search.py",
        model=model,
        api_calls=len(per_q),
        input_tokens=total_in_tok,
        output_tokens=total_out_tok,
        cost_usd=est_cost,
        note=f"{exp_id} (split={split}, n={len(per_q)})",
    )
    agg = aggregate_metrics(per_q, n_boot=1000, seed=seed)
    avg_lat = round(sum(latencies_ms) / max(1, len(latencies_ms)), 2)

    # Measure returned file_search snippet token lengths using e5 tokenizer and compare with local chunks
    counter = TokenCounter()
    fs_tok_lens: List[int] = []
    if trace_path.exists():
        for ln in trace_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            tr = json.loads(ln)
            for rr in tr.get("results") or []:
                txt = rr.get("full_text") or rr.get("text") or ""
                if txt:
                    fs_tok_lens.append(counter.count(txt))
    fs_tok_lens.sort()
    fs_chunk_stats = (
        {
            "n_returned_snippets": len(fs_tok_lens),
            "mean_tokens_e5": round(sum(fs_tok_lens) / len(fs_tok_lens), 1),
            "median_tokens_e5": fs_tok_lens[len(fs_tok_lens) // 2],
            "min_tokens_e5": min(fs_tok_lens),
            "max_tokens_e5": max(fs_tok_lens),
        }
        if fs_tok_lens
        else {"n_returned_snippets": 0}
    )

    ov = agg["overall"]
    document_level = {
        "doc_recall@1": ov["doc_recall@1"],
        "doc_recall@3": ov["doc_recall@3"],
        "doc_recall@5": ov["doc_recall@5"],
        "doc_recall@10": ov["doc_recall@10"],
        "doc_recall@20": ov["doc_recall@20"],
    }
    chunk_level = {
        "recall@1": ov["recall@1"],
        "recall@3": ov["recall@3"],
        "recall@5": ov["recall@5"],
        "recall@10": ov["recall@10"],
        "recall@20": ov["recall@20"],
        "mrr@10": ov["mrr@10"],
        "ndcg@10": ov["ndcg@10"],
    }

    payload = {
        "exp_id": exp_id,
        "baseline": "openai_file_search",
        "model": model,
        "goldset_path": str(gpath),
        "goldset_label": "smoke/debug" if "smoke" in gpath.name else "reviewed",
        "split": split,
        "n_questions": len(per_q),
        "goldset_sha256": goldset_sha,
        "max_num_results": max_num_results,
        "avg_latency_ms": avg_lat,
        "input_tokens": total_in_tok,
        "output_tokens": total_out_tok,
        "estimated_cost_usd": round(est_cost, 5),
        "stopped_by_budget": stopped_by_budget,
        "cleanup": cleanup_info,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "document_level": document_level,
        "chunk_level": chunk_level,
        "snippet_token_stats_e5": fs_chunk_stats,
        "local_chunk_comparison_e5": _local_chunk_token_stats(),
        "metrics": agg,
    }
    (out_dir / "metrics.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out_dir / "cleanup_meta.json").write_text(json.dumps(cleanup_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    ov = agg["overall"]
    print(
        f"[{exp_id}] R@5={ov['recall@5']['mean']:.3f} R@10={ov['recall@10']['mean']:.3f} "
        f"MRR@10={ov['mrr@10']['mean']:.3f} nDCG@10={ov['ndcg@10']['mean']:.3f} "
        f"DocR@5={ov['doc_recall@5']['mean']:.3f} avg_ms={avg_lat:.0f} cost~${est_cost:.4f}"
    )
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate OpenAI Responses API file_search baseline")
    parser.add_argument("--goldset", type=Path, required=True)
    parser.add_argument("--exp-id", required=True)
    parser.add_argument("--model", default="gpt-6-luna")
    parser.add_argument("--split", default="all", choices=["all", "dev", "test"])
    parser.add_argument("--max-num-results", type=int, default=20)
    parser.add_argument("--max-cost-usd", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_openai_file_search(
        goldset_path=args.goldset,
        exp_id=args.exp_id,
        model=args.model,
        split=args.split,
        max_num_results=args.max_num_results,
        max_cost_usd=args.max_cost_usd,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
