"""Tests for Mission 3 Block 4: Document versioning (effective_date, superseded_by, only_current) and short-query expansion."""

from __future__ import annotations

from rag_lab.retrieval.query_enhancer import expand_short_query_with_titles
from rag_lab.retrieval.versioning import (
    extract_effective_date,
    filter_current_hits,
    get_superseded_doc_ids,
    load_version_metadata,
)


def test_extract_effective_date():
    assert extract_effective_date("aitu_academic_policy_ru", "ДП-AITU-01, утв. 03.09.2026") == "2026-09-03"
    assert extract_effective_date("antikor_national_report_2024_ru", "2024") == "2024"
    assert extract_effective_date("rk_anticorruption_concept_2022_2026", "2022-2026") == "2022"


def test_version_metadata_marks_2021_antikor_superseded_by_2024():
    meta = load_version_metadata()
    assert "antikor_national_report_2021_ru" in meta
    assert meta["antikor_national_report_2021_ru"]["superseded_by"] == "antikor_national_report_2024_ru"
    assert meta["antikor_national_report_2021_ru"]["is_current"] == "false"
    assert meta["antikor_national_report_2024_ru"]["is_current"] == "true"


def test_filter_current_hits_default_excludes_superseded():
    hits = [
        {"chunk_id": "c1", "doc_id": "antikor_national_report_2021_ru", "score": 0.9},
        {"chunk_id": "c2", "doc_id": "antikor_national_report_2024_ru", "score": 0.85},
    ]
    sup = get_superseded_doc_ids()
    cur = filter_current_hits(hits, only_current=True, superseded_ids=sup)
    assert [h["doc_id"] for h in cur] == ["antikor_national_report_2024_ru"]
    all_h = filter_current_hits(hits, only_current=False, superseded_ids=sup)
    assert len(all_h) == 2


def test_short_query_expansion_triggers_only_below_threshold():
    titles = [("KASE", "Антикоррупционный стандарт"), ("AITU", "Академическая политика")]
    q_long = "Какой максимальный процент пропусков занятий разрешён студентам Astana IT University?"
    out_l, trig_l = expand_short_query_with_titles(q_long, titles, max_words=6)
    assert not trig_l and out_l == q_long

    q_short = "KASE подарок срок"
    out_s, trig_s = expand_short_query_with_titles(q_short, titles, max_words=6)
    assert trig_s and "Антикоррупционный стандарт" in out_s
