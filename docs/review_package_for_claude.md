# Review Package for Claude — Midpoint (after Mission 2 Block 3)

**Project:** `rag_lab` (AITU MSc Thesis: *Development of a Corporate AI Assistant Based on RAG for Analysis of Internal Organizational Documents*)  
**Validation status:** All metrics currently `validation_level="auto_dual (серебряный)"` until human review in Block 9.  
**Hardware:** RTX 3070 Laptop 8 GB VRAM, 16 GB RAM. **Cumulative API spend:** ~$0.81 / $8.48. **Key leaks:** 0.

---

## 1. Key Experimental Tables (with evidence paths)

### Table 1 — RQ1 Retrieval: Confirmatory P1–P7 (`split=test`, `n=113`, `results/report_retrieval_2026-12-19/report.md`) & External Validation (`v2`, `n=68`, `results/m2_block2/external_validation_results.json`)
| Config | v1 Test (22d, `n=93`) R@5 | v1 MRR@10 | p_holm (vs base) | v1 on 42d R@5 | **v2 External (20 unseen docs, `n=68`) R@5 [95% CI]** | v2 MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| `avara_like` (FlashRank EN) | 0.210 | 0.143 | — | 0.226 | 0.456 [0.353, 0.574] | 0.291 |
| `center` (`t0 + hybrid_rrf`) | 0.452 | 0.312 | — | 0.462 | 0.647 [0.529, 0.765] | 0.442 |
| `title_on` (`t1 + hybrid_rrf`) | **0.656** | **0.529** | **0.0000** | 0.720 | **0.779 [0.677, 0.868]** | **0.585** |
| `bge_m3` (`t0 + hybrid_rrf_bge`) | **0.634** | **0.475** | **0.0000** | 0.634 | **0.809 [0.706, 0.897]** | **0.649** |
| **Frozen v1 (`t1 + rrf + bge_m3`)** | **0.839*** | **0.730*** | post-hoc | **0.860** | **0.956 [0.897, 1.000]** | **0.883** |
| OpenAI `file_search` (cloud) | 0.398 | 0.300 | — | — | — | — |

*\* `docling_t1_rrf_bge` on 22d (`determinism=True`); `pymupdf_text_t1_rrf_bge` on 42d (`config_hash=e0adca9bc621`). P1 (parser) and P2 (chunker) were non-significant (`p_holm=1.0000`).*

### Table 2 — RQ2 Generation: Full Test (`n=113`) vs Hard Subset (`n=66` ans where 3× `no_context` fails) (`results/m2_block1/hard_subset_summary.json`, `results/report_generation_2026-12-19/report.md`)
| Contour | Full Corr [95% CI] | **Hard Ans (`n=66`) Corr [95% CI]** | Faith (Hard) | p50 ms | VRAM | $/1k Q | Judge1 (`gpt6`) vs Judge2 (`qwen2.5`, `n=50`) |
|---|---:|---:|---:|---:|---:|---:|---|
| `ctrl_no_context` | 0.310 [0.243,0.389] | **0.114 [0.061,0.167]** | 0.424 | 5492 | 0 | $0.20 | — |
| **C1 Cloud `file_search`** | 0.504 [0.411,0.602] | **0.356 [0.250,0.470]** | 0.955 | 5464 | 0 | $0.19 | 0.55 vs 0.48 (`+0.07`) |
| **C3 Local `qwen2.5:7b`** | 0.699 [0.633,0.770] | **0.614 [0.523,0.712]** | 0.844 | 4106 | 7662 MB | **$0.00** | 0.65 vs 0.63 (`+0.02`) |
| **C2 Hybrid `gpt-6-luna`** | **0.872 [0.814,0.925]** | **0.826 [0.735,0.902]** | **0.970** | **1924** | 0* | $0.25 | **0.86 vs 0.75 (`+0.11`)** |
| `gen_voice_kiosk` (C2) | 0.845 [0.783,0.898] | — | 0.963 (full) | **1223** | 0* | $0.22 | 100% clean, 97.4% ≤180ch |
| `ctrl_oracle` | 0.996 [0.987,1.000] | 1.000 | 1.000 | 1106 | 0 | $0.07 | — |

### Table 3 — Benchmark Hardening & Error Analysis (`results/m2_block1/`, `results/m2_block3/`)
- **Expanded silver goldset (`eval/goldset_silver_v2.jsonl`):** 351 Qs (`dev=115, test=236; 133 EN, 218 RU; 25 out_of_corpus, 28 in_corpus_hard`).
- **Dual Judge (`gpt-6-luna` vs `qwen2.5:7b`, `n=150`):** binary agreement `96.7%` (`κ=0.9095`), 3-class `κ=0.6795`, `r=0.8596`. Self-preference bias `+0.07..+0.11` detected on C1/C2, but ranking `C2 > C3 > C1` holds under BOTH judges.
- **Unanswerables (`v2` test `n=34`):** `hybrid_gpt6luna` abstains `94.4%` on `out_of_corpus` (17/18) but drops to **`62.5%`** on `in_corpus_hard` (10/16); `qwen2.5:7b` abstains `100%` / `93.8%`.
- **Perturbation Robustness (`n=100`):** `docling_t1_rrf_bge` is robust on `typos` (`0.85→0.85`), `mixed_ru_en` (`0.95→0.95`), `colloquial` (`0.90→0.85`), but drops on `translit` (`1.00→0.35`, recovered to **`0.80`** via Fix A) and `short_keywords` (`0.70→0.30`, unsolved).
- **Pilot Kazakh (`kk→ru/en`, `n=30`):** `docling_t1_rrf_bge` achieves **`R@5=0.633`** vs `bm25=0.133`.
- **Bilingual expansion (Fix B):** doubled `cross_lingual` (`0.438 → 0.875`) but hurt clean `dev` (`0.927 → 0.780`) → rejected as unconditional default; recommended only as low-confidence fallback.

---

## 2. Where We Are Uncertain (with numbers) & Contestable Decisions
1. **Self-preference vs cross-family judge bias:** `gpt-6-luna` favors C2 over C3 by `+0.21` (`0.86 vs 0.65`), while `qwen2.5:7b` puts the gap at `+0.12` (`0.75 vs 0.63`). Human audit of `eval/judge_audit.csv` (40 items) is still pending.
2. **External v2 sample size (`n=68` < 100):** strict dual validation rejected 71/139 v2 candidates (agreement 51.8%); v2 has no `multi_section` questions, explaining why v2 absolute R@5 (`0.956`) exceeds v1 (`0.860`).
3. **`in_corpus_hard` count (`28` total, `16` in test) and regex abstention metric:** `62.5%` for `gpt-6-luna` may slightly undercount soft refusals; BM25-only screening might miss a rare semantic answer.
4. **Using `pymupdf_text` instead of `docling_md` on 42-doc external validation:** justified by P1 non-significance (`p_holm=1.0000`) and 20× speed, but an opponent could ask for `docling_md` on v2 as well.

---

## 3. Seven Concrete Questions for Claude's Review
1. Given that BOTH `gpt-6-luna` (`+0.21`) and `qwen2.5:7b` (`+0.12`) agree on `C2 > C3 > C1`, is reporting both judges as lower/upper bounds of the C2−C3 gap sufficient for MSc defense until `judge_audit.csv` is scored by a human?
2. Should we keep `eval/goldset_external_v2.jsonl` at `n=68` (strict dual-accepted, non-overlapping 95% CIs) or relax Validator 2 to reach `n≥100`?
3. How should we frame the `in_corpus_hard` abstention drop (`94.4% → 62.5%` for `gpt-6-luna`) — as a limitation of `gen_v1` prompt or as evidence for adding a retrieval-score abstention threshold?
4. Is excluding unconditional Fix A (acronym expansion) and Fix B (bilingual concatenation) based on `dev` degradation (`-4.9` / `-14.7 p.p.`), while keeping conditional `looks_like_ru_translit`, methodologically clean?
5. On 8 GB VRAM (Block 4), what is the strongest framing for running `e5-small` + `bge-reranker` on CPU (~300–600 ms) vs sequential GPU offloading when paired with a 4–7B Q4 Ollama LLM?
6. For Block 5 (Prompt Injection ≥80 attacks), what attack categories beyond multilingual/table/metadata/no-trigger-word are most likely to be asked about by a thesis committee?
7. Are any of our current claims in `docs/results_summary.md` overstating what `auto_dual` silver validation supports?
