"""Phase B.3: Control retrieval baselines on split=test (Random, Oracle, Title-only BM25).

Usage:
    .venv-retrieval\\Scripts\\python.exe scripts/run_control_baselines.py --goldset eval/goldset_silver.jsonl --split test
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.evaluate import load_goldset
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import aggregate_metrics, evaluate_single_question
from rag_lab.retrieval.bm25_index import BM25Index


def _load_chunks(ingest_run_id: str) -> List[Dict[str, Any]]:
    p = ROOT / "data" / "chunks" / ingest_run_id / "chunks.jsonl"
    return [json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _load_manifest_meta() -> Dict[str, Dict[str, str]]:
    out = {}
    with (ROOT / "corpus" / "manifest.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            out[r["doc_id"].strip()] = {"title": r.get("title", ""), "source_org": r.get("source_org", "")}
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Random, Oracle, and Title-only BM25 control baselines")
    parser.add_argument("--goldset", type=Path, default=ROOT / "eval" / "goldset_silver.jsonl")
    parser.add_argument("--split", default="test")
    parser.add_argument("--ingest-run", default="c22_pymupdf_text_recursive_400_60_t0")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    questions, full_sha, _, _ = load_goldset(goldset_path=args.goldset, split=args.split)
    chunks = _load_chunks(args.ingest_run)
    chunk_by_id = {c["chunk_id"]: c for c in chunks}
    doc_meta = _load_manifest_meta()

    # 1. Random baseline
    rng = random.Random(args.seed)
    pq_rand = []
    for q in questions:
        picks = rng.sample(chunks, min(20, len(chunks)))
        hits = [{"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "rank": i + 1, "score": 1.0 / (i + 1)} for i, c in enumerate(picks)]
        pq_rand.append(evaluate_single_question(q, hits, chunk_by_id))
    agg_rand = aggregate_metrics(pq_rand, n_boot=1000, seed=args.seed)

    # 2. Oracle baseline (places matching gold chunk(s) at rank 1..)
    pq_oracle = []
    for q in questions:
        evs = q.get("evidence") or []
        hits = []
        used = set()
        for ev in evs:
            for c in chunks:
                if c["chunk_id"] not in used and chunk_matches_evidence(c, ev):
                    hits.append({"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "rank": len(hits) + 1, "score": 1.0})
                    used.add(c["chunk_id"])
                    break
        for c in chunks:
            if len(hits) >= 20:
                break
            if c["chunk_id"] not in used:
                hits.append({"chunk_id": c["chunk_id"], "doc_id": c["doc_id"], "rank": len(hits) + 1, "score": 0.01})
                used.add(c["chunk_id"])
        pq_oracle.append(evaluate_single_question(q, hits, chunk_by_id))
    agg_oracle = aggregate_metrics(pq_oracle, n_boot=1000, seed=args.seed)

    # 3. Title-only BM25 baseline (only doc title + source_org, NO body text!)
    title_chunks = []
    for c in chunks:
        dm = doc_meta.get(c["doc_id"], {})
        title_chunks.append({
            **c,
            "index_text": f"{dm.get('title', '')} {dm.get('source_org', '')}",
        })
    bm_title = BM25Index(title_chunks, tokenization="stem")
    pq_title = []
    for q in questions:
        raw_hits, _ = bm_title.search(q["question"], top_k=20)
        hits = [{"chunk_id": chunks[idx]["chunk_id"], "doc_id": chunks[idx]["doc_id"], "rank": r + 1, "score": sc} for r, (idx, sc) in enumerate(raw_hits)]
        pq_title.append(evaluate_single_question(q, hits, chunk_by_id))
    agg_title = aggregate_metrics(pq_title, n_boot=1000, seed=args.seed)

    out_dir = ROOT / "results" / "control_baselines_test"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "goldset": str(args.goldset),
        "goldset_sha256": full_sha,
        "split": args.split,
        "n_questions": len(questions),
        "ingest_run": args.ingest_run,
        "random": agg_rand["overall"],
        "oracle": agg_oracle["overall"],
        "title_only_bm25": agg_title["overall"],
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = [
        f"# Контрольные базовые линии (split=`{args.split}`, n={len(questions)})",
        "",
        "| Базовая линия | R@1 | R@5 | R@10 | MRR@10 | nDCG@10 | Doc R@5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name, ov in [("random", agg_rand["overall"]), ("title_only_bm25", agg_title["overall"]), ("oracle", agg_oracle["overall"])]:
        lines.append(
            f"| `{name}` | {ov['recall@1']['mean']:.3f} | {ov['recall@5']['mean']:.3f} | {ov['recall@10']['mean']:.3f} | "
            f"{ov['mrr@10']['mean']:.3f} | {ov['ndcg@10']['mean']:.3f} | {ov['doc_recall@5']['mean']:.3f} |"
        )
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
