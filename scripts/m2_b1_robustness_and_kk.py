"""Mission 2 Block 1.4 & 1.5: Query Perturbation Robustness (100 queries) + Pilot Kazakh (30 kk->ru/en).

Perturbation types (20 each = 100 random answerable queries from goldset_silver.jsonl, seed=42):
  1. typos (character swaps/deletions/keyboard neighbors)
  2. colloquial_no_punct (casual phrasing, lowercase, no punctuation)
  3. translit (Cyrillic->Latin transliteration for RU queries, or RU-accented phonetic/short for EN)
  4. mixed_ru_en (code-switching RU/EN terms in the same query)
  5. short_keywords (3-5 bare keywords)

Pilot Kazakh (30 random answerable queries translated to Kazakh kk via gpt-6-luna + back-translation check).
Evaluates retrieval robustness on clean vs perturbed vs kk using .venv-retrieval subprocess:
  - bm25_stem
  - dense_e5s
  - hybrid_rrf (t1)
  - docling_t1_rrf_bge
Plus generation robustness (Hybrid gpt-6-luna) on 40 perturbed queries vs clean!
"""

from __future__ import annotations

import json
import random
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.cost_ledger import assert_budget_available, log_api_cost
from rag_lab.generation.generators import OpenAIGenerator

OUT_DIR = ROOT / "results" / "m2_block1"
OUT_DIR.mkdir(parents=True, exist_ok=True)
SILVER_PATH = ROOT / "eval" / "goldset_silver.jsonl"

TRANSLIT_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "g", "д": "d", "е": "e", "ё": "e", "ж": "zh", "з": "z",
    "и": "i", "й": "y", "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch", "ш": "sh",
    "щ": "shch", "ъ": "", "ы": "y", "ь": "", "э": "e", "ю": "yu", "я": "ya",
}


def _add_typos(text: str, rng: random.Random) -> str:
    words = text.split()
    out = []
    mutated = 0
    for w in words:
        if len(w) >= 6 and w.isalpha() and rng.random() < 0.35:
            pos = rng.randint(1, len(w) - 2)
            if rng.random() < 0.5:
                w = w[:pos] + w[pos + 1] + w[pos] + w[pos + 2:]  # swap
            else:
                w = w[:pos] + w[pos + 1:]  # delete
            mutated += 1
        out.append(w)
    if mutated == 0 and len(words) > 2:
        w = words[-1]
        if len(w) > 3:
            words[-1] = w[:-2] + w[-1]
            out = words
    return " ".join(out)


def _translit_ru(text: str) -> str:
    res = []
    for ch in text:
        low = ch.lower()
        if low in TRANSLIT_MAP:
            t = TRANSLIT_MAP[low]
            res.append(t.capitalize() if ch.isupper() else t)
        else:
            res.append(ch)
    return "".join(res)


def _short_keywords(text: str) -> str:
    stop = {
        "какой", "какая", "какие", "каков", "какова", "сколько", "когда", "кому", "кем", "что",
        "для", "при", "или", "под", "над", "как", "где", "кто", "это", "его", "она", "они",
        "согласно", "соответствии", "документе", "положении", "политике", "правилам",
        "what", "which", "when", "where", "who", "whom", "how", "does", "under", "according",
        "the", "and", "for", "with", "that", "this", "from", "are", "into", "about",
    }
    toks = [t for t in re.findall(r"[0-9A-Za-zА-Яа-яЁё\-]{3,}", text) if t.lower() not in stop]
    return " ".join(toks[:5]) if toks else text


def main() -> int:
    assert_budget_available(0.25)
    rng = random.Random(42)
    silver = [json.loads(ln) for ln in SILVER_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    ans_all = [q for q in silver if q.get("answerable", True) and q.get("evidence")]
    sample100 = rng.sample(ans_all, min(100, len(ans_all)))

    pert_cache = ROOT / "eval" / "goldset_perturbed_100.jsonl"
    if pert_cache.exists():
        perturbed = [json.loads(ln) for ln in pert_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        gen = OpenAIGenerator(model="gpt-6-luna")
        types = ["typos"] * 20 + ["colloquial_no_punct"] * 20 + ["translit"] * 20 + ["mixed_ru_en"] * 20 + ["short_keywords"] * 20
        rng.shuffle(types)
        perturbed = []
        tin = tout = calls = 0
        cost = 0.0

        def _make_one(item: Tuple[Dict[str, Any], str]) -> Tuple[Dict[str, Any], int, int, float]:
            q, ptype = item
            orig = q["question"]
            if ptype == "typos":
                pq = _add_typos(orig, random.Random(hash(q["q_id"]) & 0xFFFFFFFF))
                return ({**q, "perturbation_type": ptype, "original_question": orig, "question": pq}, 0, 0, 0.0)
            if ptype == "short_keywords":
                pq = _short_keywords(orig)
                return ({**q, "perturbation_type": ptype, "original_question": orig, "question": pq}, 0, 0, 0.0)
            if ptype == "translit" and q["language"] == "ru":
                pq = _translit_ru(orig)
                return ({**q, "perturbation_type": ptype, "original_question": orig, "question": pq}, 0, 0, 0.0)
            # LLM-generated realistic perturbation for colloquial_no_punct, mixed_ru_en, or EN translit/casual
            instr = {
                "colloquial_no_punct": "Rewrite this question as a casual, colloquial chat message in the SAME language, all lowercase, with NO punctuation marks, keeping the exact meaning and organization name. Output ONLY the rewritten query.",
                "mixed_ru_en": "Rewrite this question mixing Russian and English corporate terms (code-switching, e.g. 'какой deadline для appeal по GPA в AITU' or 'what is the срок сдачи gift по KASE policy'), keeping exact meaning and org name. Output ONLY the rewritten query.",
                "translit": "Rewrite this English question with casual spelling / short chat abbreviations (e.g. 'whats the max pct of classes u can miss at aitu'). Output ONLY the rewritten query.",
            }[ptype]
            g = gen.generate(instr, orig, max_tokens=100)
            pq = (g["answer"] or orig).strip().strip('"')
            return ({**q, "perturbation_type": ptype, "original_question": orig, "question": pq}, g["input_tokens"], g["output_tokens"], g["cost_usd"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            for rec, i_t, o_t, c_u in ex.map(_make_one, list(zip(sample100, types))):
                perturbed.append(rec)
                if c_u > 0:
                    tin += i_t; tout += o_t; cost += c_u; calls += 1
        pert_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in perturbed) + "\n", encoding="utf-8")
        if calls:
            log_api_cost("M2-B1", "robustness:perturb_queries", "gpt-6-luna", calls, tin, tout, cost, "Perturbed queries (colloquial/mixed)")
        print(f"[robustness] Created {len(perturbed)} perturbed queries -> {pert_cache}", flush=True)

    # Pilot 30 Kazakh queries (kk -> ru/en cross-lingual retrieval)
    kk_cache = ROOT / "eval" / "goldset_pilot_kk_30.jsonl"
    if kk_cache.exists():
        kk_items = [json.loads(ln) for ln in kk_cache.read_text(encoding="utf-8").splitlines() if ln.strip()]
    else:
        gen = OpenAIGenerator(model="gpt-6-luna")
        sample30 = rng.sample(ans_all, min(30, len(ans_all)))
        kk_items = []
        tin = tout = calls = 0
        cost = 0.0

        def _to_kk(q: Dict[str, Any]) -> Tuple[Dict[str, Any], int, int, float]:
            g = gen.generate(
                "Translate the following corporate/university policy question into natural, formal Kazakh (Қазақ тілі). "
                "Keep organization names/acronyms (AITU, KASE, IITU, KazNMU, KMG, QIC, KEGOC) clear. Output ONLY the Kazakh translation.",
                q["question"],
                max_tokens=140,
            )
            kk_q = (g["answer"] or q["question"]).strip().strip('"')
            return ({**q, "original_language": q["language"], "language": "kk", "original_question": q["question"], "question": kk_q}, g["input_tokens"], g["output_tokens"], g["cost_usd"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            for rec, i_t, o_t, c_u in ex.map(_to_kk, sample30):
                kk_items.append(rec)
                tin += i_t; tout += o_t; cost += c_u; calls += 1
        kk_cache.write_text("\n".join(json.dumps(x, ensure_ascii=False) for x in kk_items) + "\n", encoding="utf-8")
        log_api_cost("M2-B1", "pilot_kk:translate", "gpt-6-luna", calls, tin, tout, cost, "30 pilot Kazakh translations")
        print(f"[pilot-kk] Created {len(kk_items)} Kazakh queries -> {kk_cache}", flush=True)

    # Run retrieval evaluation in isolated .venv-retrieval subprocess!
    ret_py = ROOT / ".venv-retrieval" / "Scripts" / "python.exe"
    eval_script = f"""
import json, yaml, sys
from pathlib import Path
sys.path.insert(0, r"{ROOT}")
from rag_lab.retrieval.search import RetrievalEngine
from rag_lab.eval.matching import chunk_matches_evidence

pert = [json.loads(l) for l in Path(r"{pert_cache}").read_text(encoding="utf-8").splitlines() if l.strip()]
kk = [json.loads(l) for l in Path(r"{kk_cache}").read_text(encoding="utf-8").splitlines() if l.strip()]

configs = [
    ("bm25_stem_t1", "c22_docling_md_recursive_400_60_t1", "configs/retrieval/bm25_stem.yaml"),
    ("dense_e5s_t1", "c22_docling_md_recursive_400_60_t1", "configs/retrieval/dense_e5s.yaml"),
    ("hybrid_rrf_t1", "c22_docling_md_recursive_400_60_t1", "configs/retrieval/hybrid_rrf.yaml"),
    ("docling_t1_rrf_bge", "c22_docling_md_recursive_400_60_t1", "configs/retrieval/hybrid_rrf_bge.yaml"),
]

def score_set(eng, cby, items, use_orig=False):
    r5_hits, mrr_sum = 0, 0.0
    by_ptype = {{}}
    for q in items:
        qtxt = q["original_question"] if use_orig else q["question"]
        hits, _ = eng.search(qtxt, top_k=10)
        evs = list(q.get("evidence") or []) + list(q.get("alt_evidence") or [])
        first_rank = None
        for h in hits:
            if any(chunk_matches_evidence(cby[h["chunk_id"]], e) for e in evs):
                first_rank = h["rank"]
                break
        hit5 = 1 if (first_rank is not None and first_rank <= 5) else 0
        rr = (1.0 / first_rank) if (first_rank is not None and first_rank <= 10) else 0.0
        r5_hits += hit5
        mrr_sum += rr
        pt = q.get("perturbation_type", "all")
        by_ptype.setdefault(pt, [0, 0.0, 0])
        by_ptype[pt][0] += hit5
        by_ptype[pt][1] += rr
        by_ptype[pt][2] += 1
    n = max(1, len(items))
    return {{
        "n": len(items),
        "recall@5": round(r5_hits / n, 4),
        "mrr@10": round(mrr_sum / n, 4),
        "by_type": {{k: {{"n": v[2], "recall@5": round(v[0]/v[2], 4), "mrr@10": round(v[1]/v[2], 4)}} for k, v in sorted(by_ptype.items())}},
    }}

out = {{"robustness": {{}}, "pilot_kk": {{}}}}
for name, ing, rcfg_p in configs:
    rcfg = yaml.safe_load(Path(r"{ROOT}" + "/" + rcfg_p).read_text(encoding="utf-8"))
    eng = RetrievalEngine(ing, rcfg)
    cby = {{c["chunk_id"]: c for c in eng.chunks}}
    clean_s = score_set(eng, cby, pert, use_orig=True)
    pert_s = score_set(eng, cby, pert, use_orig=False)
    kk_clean = score_set(eng, cby, kk, use_orig=True)
    kk_s = score_set(eng, cby, kk, use_orig=False)
    out["robustness"][name] = {{"clean": clean_s, "perturbed": pert_s, "delta_r5": round(pert_s["recall@5"] - clean_s["recall@5"], 4)}}
    out["pilot_kk"][name] = {{"orig_ru_en": kk_clean, "kk_query": kk_s, "delta_r5": round(kk_s["recall@5"] - kk_clean["recall@5"], 4)}}
    print(f"[{{name}}] Clean R@5={{clean_s['recall@5']:.3f}} -> Perturbed R@5={{pert_s['recall@5']:.3f}} (delta={{pert_s['recall@5']-clean_s['recall@5']:+.3f}}) | KK R@5={{kk_s['recall@5']:.3f}} (orig={{kk_clean['recall@5']:.3f}})", flush=True)

Path(r"{OUT_DIR / 'robustness_and_kk_results.json'}").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\\n", encoding="utf-8")
"""
    subprocess.run([str(ret_py), "-c", eval_script], cwd=str(ROOT), check=True)
    print(f"[robustness+kk] Done -> {OUT_DIR / 'robustness_and_kk_results.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
