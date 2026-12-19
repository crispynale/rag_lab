# Progress Log — `rag_lab` Thesis Mission (Phases A–G)

| Фаза | Статус | Коммит / Тег | Ключевые артефакты | Расход API (фаза / нараст.) | Блокеры / Заметки |
|---|---|---|---|---:|---|
| Init | done | `498067b` | 22 active docs, 12 ingest runs (`c22_*`), `eval/goldset_draft.jsonl` (220 Qs), retrieval bench | $0.0000 / $0.0000 | Старт миссии (фазы A–G) |
| A | done | `phase-A-done` | `eval/goldset_silver.jsonl` (164 Qs: 134 ans, 30 unans, 57 EN, dev=51, test=113), `eval/human_queue.jsonl` (30), `eval/audit_sample.jsonl` (60), `docs/validation_audit.md` (κ=0.4985), `docs/phase_A_review.md` | $0.0446 / $0.0446 | Все целевые пороги выполнены |
| B | done | `phase-B-done` | `results/report_retrieval_2026-12-19/` (P1–P7 + p_holm + 9 PNG), `results/control_baselines_test/`, `results/silver_test_openai_file_search/` (R@5=0.398), `results/dev_improvements/` (победитель `docling_t1_rrf_bge`: dev R@5=0.915, post-hoc test R@5=0.839 / MRR=0.730, determinism=True), `docs/phase_B_review.md` | $0.0389 / $0.0835 | Утечка ключа: 0; vector store удалён |
| C | done | `phase-C-done` | `results/report_generation_2026-12-19/` (Cloud=0.504, Hybrid=0.872, Local qwen2.5:7b=0.699, Oracle=0.996, NoCtx=0.310 + 2 PNG), `eval/judge_audit.csv` (40), `docs/phase_C_review.md` | $0.3917 / $0.4752 | `gemma4:e2b` исчерпала 256 ток. в hidden thinking (задокументировано); утечка ключа: 0 |
| D | done | `phase-D-done` | `configs/security/roles.yaml`, `rag_lab/security/`, `corpus_adversarial/`, `results/report_security_2026-12-19/` (RBAC pre_filter: 0% leak & R@5 pub=0.836 vs prompt_only 90% ans leak; Injection ASR: qwen2.5 80%->60%->0%, gpt-6-luna 10%->0% + 2 PNG), `tests/test_security.py`, `docs/phase_D_review.md` | $0.0051 / $0.4803 | Утечка ключа: 0; `tests/test_security.py` 4/4 |
