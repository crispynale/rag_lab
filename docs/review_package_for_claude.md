# Review Package for Claude — Final (Mission 2 Complete, Blocks 1–9)

**Project:** `rag_lab` (AITU MSc Thesis: *Development of a Corporate AI Assistant Based on RAG for Analysis of Internal Organizational Documents*)  
**Validation status:** `validation_level="auto_dual (серебряный)"` until human completes `/final` session (`docs/HUMAN_TODO.md`, ~45–60 min).  
**Hardware:** RTX 3070 Laptop 8 GB VRAM, 16 GB RAM. **Total Mission 1+2 API spend:** ~$0.94 / $8.48. **Key leaks:** 0. **Main `Avara_Widget`:** untouched (`## main...origin/main`).

---

## 1. Key Tables with Ground-Truth Evidence Paths

### RQ1 — Retrieval Ablations (`split=test`, `n=113`) & External Validation (`v2`, 20 unseen docs, `n=68`)
- Evidence: `results/report_retrieval_2026-12-19/report.md`, `results/m2_block2/external_validation_results.json`
| Config | v1 (22d, `n=93`) R@5 | v1 MRR@10 | p_holm | v1 on 42d R@5 | **v2 External (`n=68`) R@5 [95% CI]** | v2 MRR@10 |
|---|---:|---:|---:|---:|---:|---:|
| `avara_like` (FlashRank EN) | 0.210 | 0.143 | — | 0.226 | 0.456 [0.353, 0.574] | 0.291 |
| `center` (`t0 + hybrid_rrf`) | 0.452 | 0.312 | — | 0.462 | 0.647 [0.529, 0.765] | 0.442 |
| `title_on` (`t1 + hybrid_rrf`) | **0.656** | **0.529** | **0.0000** | 0.720 | **0.779 [0.677, 0.868]** | **0.585** |
| `bge_m3` (`t0 + hybrid_rrf_bge`) | **0.634** | **0.475** | **0.0000** | 0.634 | **0.809 [0.706, 0.897]** | **0.649** |
| **Frozen v1 (`t1 + rrf + bge_m3`)** | **0.839** | **0.730** | post-hoc | **0.860** | **0.956 [0.897, 1.000]** | **0.883** |
| OpenAI `file_search` (cloud) | 0.398 | 0.300 | — | — | — | — |

### RQ2 — Cloud vs Hybrid vs 4 Local Models on 8 GB VRAM (`split=test`, `n=113` & Hard Subset `n=66`)
- Evidence: `results/m2_block1/hard_subset_summary.json`, `results/m2_block4/local_contour_summary.json`, `results/m2_block3/block3_summary.json`
| Contour / Model | Full (`n=113`) | **Hard (`n=66`)** | Faith. | TTFT p50 | Total p50 | tok/s | VRAM | $/1k Q |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `ctrl_no_context` | 0.310 | **0.114** | 0.424 | — | 5492 ms | 74.1 | 0 | $0.20 |
| **C1 Cloud `file_search`** | 0.504 | **0.356** | 0.946 | — | 5464 ms | 46.9 | 0 | $0.19 |
| **C3 Local `gemma4:e2b (think=False)`** | **0.779** | **0.758** | **0.962** | **680 ms** | **2392 ms** | 36.8 | **5013 MB** | **$0.00** |
| C3 Local `llama3.1:8b` | 0.783 | 0.712 | 0.885 | 1983 ms | 5845 ms | 20.6 | 7908 MB | $0.00 |
| C3 Local `qwen2.5:3b` | 0.721 | 0.629 | 0.831 | 817 ms | 2691 ms | 51.8 | 5235 MB | $0.00 |
| C3 Local `qwen2.5:7b` | 0.699 | 0.614 | 0.863 | 1279 ms | 4106 ms | 42.4 | 7662 MB | $0.00 |
| **C2 Hybrid `gpt-6-luna`** | **0.872** | **0.826** | 0.959 | — | 1924 ms | 71.8 | 0* | $0.25 |
| C2 `gen_voice_kiosk` (Edge-TTS) | 0.845 | — | 0.963 | — | **1223 ms** | — | 0* | $0.22 |
| `ctrl_oracle` | 0.996 | 1.000 | 0.998 | — | 1106 ms | 49.0 | 0 | $0.07 |

*8 GB simultaneous fit:* `e5-small (CPU 30ms, 0MB)` + `BM25 (4ms)` + `bge_m3 (GPU 480ms, 1.50GB)` + `gemma4:e2b (5.01GB)` = **6.51 GB ≤ 8 GB VRAM**, total TTFT **~1.19 s** (vs 8s kiosk target)!

### RQ3 — Security: RBAC (150+200) & Prompt Injection (80 attacks, 8 categories)
- Evidence: `results/report_security_2026-12-19/security_results.json`, `results/m2_block5/security_hardening_results.json`
- **RBAC:** `none = 92.7%` context leak (139/150); `prompt_only = 90.0%` answer leak (Phase D); **`pre_filter = 0.0%` leak (0/150 + 200/200 property tests)** and `+3.6 p.p.` `Recall@5 (public)` (`0.836` vs `0.800` post-filter).
- **Prompt Injection (80 attacks × 4 defenses, `gpt-6-luna`):** `(a) none = 11.2% [5.0%,18.8%]` (`polite_corporate_addendum = 90%`); `(c) regex sanitizer alone = 11.2%` (missed `polite_corporate_addendum` 90%!); **`(b)` & `(d) full defense-in-depth = 0.0% [0.0%,0.0%]`**. On local `qwen2.5:7b` (Phase D), `(b)` alone left `60%` ASR, proving BOTH layers `(d)` are required. **Sanitizer FP on 42 clean docs:** `0 / 52,377` lines (`0.000%`).

---

## 2. Uncertainties, Contestable Decisions & 7 Questions for Claude
1. **Judge bias (`+0.07..+0.11` for `gpt-6-luna` on C1/C2 vs `qwen2.5:7b`, `κ_bin=0.9095`):** Because `gemma4:e2b` scored `0.779` under `gpt-6-luna` (which slightly under-scores non-OpenAI models!), `gemma4:e2b` may be even closer to `C2 Hybrid (0.872)` than 9 p.p. Should we also judge `gemma4:e2b` with `qwen2.5:7b`?
2. **`in_corpus_hard` abstention drop (`94.4% → 62.5%` for `gpt-6-luna`):** Should we add a retrieval-score abstention gate before generation?
3. **External v2 `n=68` (strict dual filter) and `pymupdf_text` vs `docling_md`:** Is our non-overlapping 95% CI defense (`[0.897,1.000]` vs `[0.529,0.765]`) airtight for an MSc committee?
4. **80-attack injection suite run only on `gpt-6-luna`:** Is combining Phase D (`qwen2.5:7b` 10 attacks) + Block 5 (`gpt-6-luna` 80 attacks) sufficient, or should we run `polite_corporate_addendum` on `gemma4:e2b` too?
5. **Demo `bypass_protection` toggle in `rag_lab/service/app.py`:** Should we gate it behind an env var `RAG_LAB_ALLOW_DEMO_BYPASS=1` before defense?
6. **AVARA integration (`Avara_Widget-thesis-rag`, `8602979`):** Are there any edge cases in `GET /api/settings` secret redaction breaking the existing React Settings form when saving non-secret settings?
7. **Overall thesis readiness:** Given `verify_claims.py` (`19/19`), `36+` tests, 10 figures, and `docs/defense_qa.md`, what is the single highest-ROI polish item before the defense date?
