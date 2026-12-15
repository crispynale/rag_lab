# Журнал экспериментов (`rag_lab`)

| id | дата | что менял | конфигурация | метрики | вывод |
|---|---|---|---|---|---|
| `smoke__grid_pymupdf_text_recursive_400_60__bm25_stem` | 2026-12-15 | `grid_pymupdf_text_recursive_400_60` × `bm25_stem` (smoke/debug) | cfg=`10b1f68fa1d4`, gold=`60e51b38a447` | R@5=0.400, R@10=0.500, MRR@10=0.281, nDCG@10=0.382, cov=1.000 | auto-logged |
| `smoke__grid_pymupdf_text_recursive_400_60__dense_e5s` | 2026-12-15 | `grid_pymupdf_text_recursive_400_60` × `dense_e5s` (smoke/debug) | cfg=`509c7ee3f723`, gold=`60e51b38a447` | R@5=0.600, R@10=0.700, MRR@10=0.412, nDCG@10=0.480, cov=1.000 | auto-logged |
| `smoke__grid_pymupdf_text_recursive_400_60__hybrid_rrf` | 2026-12-15 | `grid_pymupdf_text_recursive_400_60` × `hybrid_rrf` (smoke/debug) | cfg=`525164d9c6ce`, gold=`60e51b38a447` | R@5=0.500, R@10=0.600, MRR@10=0.381, nDCG@10=0.461, cov=1.000 | auto-logged |
| `smoke__grid_pymupdf_text_recursive_400_60__hybrid_rrf_bge` | 2026-12-15 | `grid_pymupdf_text_recursive_400_60` × `hybrid_rrf_bge` (smoke/debug) | cfg=`25648028dd65`, gold=`60e51b38a447` | R@5=0.800, R@10=0.800, MRR@10=0.583, nDCG@10=0.752, cov=1.000 | auto-logged |
| `smoke__grid_docling_md_recursive_400_60__bm25_stem` | 2026-12-15 | `grid_docling_md_recursive_400_60` × `bm25_stem` (smoke/debug) | cfg=`f8a5ced7be26`, gold=`60e51b38a447` | R@5=0.400, R@10=0.400, MRR@10=0.233, nDCG@10=0.276, cov=0.900 | auto-logged |
| `smoke__grid_docling_md_recursive_400_60__dense_e5s` | 2026-12-15 | `grid_docling_md_recursive_400_60` × `dense_e5s` (smoke/debug) | cfg=`c1307aec1fa5`, gold=`60e51b38a447` | R@5=0.500, R@10=0.500, MRR@10=0.212, nDCG@10=0.282, cov=0.900 | auto-logged |
| `smoke__grid_docling_md_recursive_400_60__hybrid_rrf` | 2026-12-15 | `grid_docling_md_recursive_400_60` × `hybrid_rrf` (smoke/debug) | cfg=`222a2277c835`, gold=`60e51b38a447` | R@5=0.400, R@10=0.600, MRR@10=0.303, nDCG@10=0.373, cov=0.900 | auto-logged |
| `smoke__grid_docling_md_recursive_400_60__hybrid_rrf_bge` | 2026-12-15 | `grid_docling_md_recursive_400_60` × `hybrid_rrf_bge` (smoke/debug) | cfg=`93c616d3503f`, gold=`60e51b38a447` | R@5=0.700, R@10=0.700, MRR@10=0.483, nDCG@10=0.539, cov=0.900 | auto-logged |
