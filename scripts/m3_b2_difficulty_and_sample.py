"""Mission 3 Block 2 (Part 1): Compare v1_test vs v2_external difficulty & sample 120 passages from v2 docs."""

from __future__ import annotations

import csv
import json
import random
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

OUT_DIR = ROOT / "results" / "m3_block2"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STOPWORDS = {
    "the", "and", "for", "that", "with", "from", "this", "are", "was", "were", "what", "which", "who",
    "how", "when", "where", "does", "can", "may", "must", "shall", "under", "into", "about", "their",
    "его", "для", "что", "как", "при", "или", "под", "над", "без", "все", "его", "она", "они", "это",
    "какие", "какой", "какая", "какую", "каким", "кто", "где", "когда", "сколько", "согласно", "рамках",
}


def content_tokens(text: str) -> set[str]:
    toks = re.findall(r"[a-zа-яёәіңғүұқөһ0-9]+", (text or "").lower())
    return {t for t in toks if len(t) >= 3 and t not in STOPWORDS}


def analyze_dataset_features(qs: list[dict], manifest_by_id: dict[str, dict]) -> dict:
    jaccards = []
    q_in_quote_ratios = []
    quote_chars = []
    quote_words = []
    q_words = []
    langs = Counter()
    qtypes = Counter()
    org_mentions = 0

    for q in qs:
        qtxt = q.get("question", "")
        evs = q.get("evidence") or []
        quote = " ".join(e.get("quote", "") for e in evs)
        qt = content_tokens(qtxt)
        et = content_tokens(quote)
        inter = len(qt & et)
        union = len(qt | et)
        jaccards.append(inter / union if union else 0.0)
        q_in_quote_ratios.append(inter / len(qt) if qt else 0.0)
        quote_chars.append(len(quote))
        quote_words.append(len(quote.split()))
        q_words.append(len(qtxt.split()))
        langs[q.get("language", "?")] += 1
        qtypes[q.get("question_type", "?")] += 1

        doc_id = evs[0].get("doc_id", "") if evs else ""
        org = (manifest_by_id.get(doc_id, {}).get("source_org") or "").lower()
        org_toks = [t for t in re.findall(r"[a-zа-яё0-9]+", org) if len(t) >= 3]
        if any(t in qtxt.lower() for t in org_toks):
            org_mentions += 1

    n = max(1, len(qs))
    return {
        "n": len(qs),
        "mean_jaccard_q_quote": round(sum(jaccards) / n, 4),
        "mean_q_tokens_in_quote_ratio": round(sum(q_in_quote_ratios) / n, 4),
        "mean_quote_chars": round(sum(quote_chars) / n, 1),
        "mean_quote_words": round(sum(quote_words) / n, 1),
        "mean_question_words": round(sum(q_words) / n, 1),
        "org_mention_rate": round(org_mentions / n, 4),
        "languages": dict(langs),
        "question_types": dict(qtypes),
    }


def eval_bm25_and_dense_separately() -> dict:
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    code = f"""
import json, sys, yaml
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.matching import chunk_matches_evidence
from rag_lab.eval.metrics import clopper_pearson_ci, bootstrap_ci

v1 = [json.loads(l) for l in Path(r"{ROOT / 'eval' / 'goldset_silver.jsonl'}").read_text(encoding='utf-8').splitlines() if l.strip()]
v1 = [q for q in v1 if q.get('split') == 'test' and q.get('answerable', True) and q.get('evidence')]
v2 = [json.loads(l) for l in Path(r"{ROOT / 'eval' / 'goldset_external_v2.jsonl'}").read_text(encoding='utf-8').splitlines() if l.strip()]

configs = [
    ("bm25_t0", "v2_all_pymupdf_text_recursive_400_60_t0", "configs/retrieval/bm25_stem.yaml"),
    ("bm25_t1", "v2_all_pymupdf_text_recursive_400_60_t1", "configs/retrieval/bm25_stem.yaml"),
    ("dense_e5_t0", "v2_all_pymupdf_text_recursive_400_60_t0", "configs/retrieval/dense_e5s.yaml"),
    ("dense_e5_t1", "v2_all_pymupdf_text_recursive_400_60_t1", "configs/retrieval/dense_e5s.yaml"),
]

def run_set(eng, cby, qs):
    r5s, mrrs = [], []
    for q in qs:
        hits, _ = eng.search(q["question"], top_k=10)
        evs = list(q.get("evidence") or []) + list(q.get("alt_evidence") or [])
        fr = None
        for h in hits:
            if any(chunk_matches_evidence(cby[h["chunk_id"]], e) for e in evs):
                fr = h["rank"]
                break
        r5s.append(1.0 if (fr is not None and fr <= 5) else 0.0)
        mrrs.append((1.0 / fr) if (fr is not None and fr <= 10) else 0.0)
    k5 = sum(1 for x in r5s if x >= 0.5)
    return {{
        "n": len(qs),
        "recall@5": clopper_pearson_ci(k5, len(qs)),
        "mrr@10": bootstrap_ci(mrrs, seed=42),
    }}

out = {{}}
for name, ing, rcfg_p in configs:
    rcfg = yaml.safe_load((Path(r"{ROOT}") / rcfg_p).read_text(encoding='utf-8'))
    eng = RetrievalEngine(ing, rcfg)
    cby = {{c["chunk_id"]: c for c in eng.chunks}}
    out[name] = {{"v1_test": run_set(eng, cby, v1), "v2_external": run_set(eng, cby, v2)}}
    print(f"[{{name}}] v1 R@5={{out[name]['v1_test']['recall@5']['mean']:.3f}} | v2 R@5={{out[name]['v2_external']['recall@5']['mean']:.3f}}", flush=True)

Path(r"{OUT_DIR / 'bm25_dense_v1_vs_v2.json'}").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\\n", encoding='utf-8')
"""
    subprocess.run([str(ret_py), "-c", code], cwd=str(ROOT), check=True)
    return json.loads((OUT_DIR / "bm25_dense_v1_vs_v2.json").read_text(encoding="utf-8"))


def sample_v2_passages(manifest_by_id: dict[str, dict]) -> list[dict]:
    chunks_path = ROOT / "data" / "chunks" / "v2_all_pymupdf_text_recursive_400_60_t0" / "chunks.jsonl"
    by_doc: dict[str, list[dict]] = {}
    for ln in chunks_path.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        c = json.loads(ln)
        did = c.get("doc_id", "")
        if did.startswith("v2_"):
            txt = (c.get("text") or "").strip()
            # Filter out very short chunks, TOCs, or pure headers
            if len(txt) >= 350 and txt.count("....") < 3 and not txt.lower().startswith("contents"):
                by_doc.setdefault(did, []).append(c)

    rng = random.Random(20261219)
    sampled = []
    for did in sorted(by_doc.keys()):
        pool = by_doc[did]
        meta = manifest_by_id.get(did, {})
        # Sample 6 evenly spread chunks across the document (avoiding page 1 cover if possible)
        non_cover = [c for c in pool if (c.get("page_start") or 1) >= 2] or pool
        if len(non_cover) <= 6:
            chosen = non_cover
        else:
            step = len(non_cover) / 6.0
            chosen = [non_cover[min(len(non_cover) - 1, int(i * step + rng.uniform(0, step * 0.6)))] for i in range(6)]
        for idx, c in enumerate(chosen, start=1):
            sampled.append({
                "sample_id": f"{did}__s{idx}",
                "doc_id": did,
                "title": meta.get("title", ""),
                "source_org": meta.get("source_org", ""),
                "doc_language": meta.get("language", "ru"),
                "page": c.get("page_start") or 1,
                "chunk_id": c["chunk_id"],
                "text": c["text"][:1100],
            })
    return sampled


def main() -> int:
    manifest_by_id = {}
    with (ROOT / "corpus" / "manifest.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            manifest_by_id[row["doc_id"]] = row

    v1 = [json.loads(l) for l in (ROOT / "eval" / "goldset_silver.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_test = [q for q in v1 if q.get("split") == "test" and q.get("answerable", True) and q.get("evidence")]
    v2_ext = [json.loads(l) for l in (ROOT / "eval" / "goldset_external_v2.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    feat_v1 = analyze_dataset_features(v1_test, manifest_by_id)
    feat_v2 = analyze_dataset_features(v2_ext, manifest_by_id)
    bm25_dense = eval_bm25_and_dense_separately()

    comparison = {
        "v1_test_features": feat_v1,
        "v2_external_features": feat_v2,
        "bm25_and_dense_on_42docs": bm25_dense,
    }
    (OUT_DIR / "difficulty_comparison.json").write_text(json.dumps(comparison, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(comparison, ensure_ascii=False, indent=2))

    sampled = sample_v2_passages(manifest_by_id)
    (OUT_DIR / "v2_sampled_passages.json").write_text(json.dumps(sampled, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Sampled {len(sampled)} passages across {len({s['doc_id'] for s in sampled})} v2 docs.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
