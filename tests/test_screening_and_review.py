"""Tests for Part 4 (alt_evidence & strict metrics), Part 1 (screen_goldset), and Part 3 (review server)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag_lab.eval.metrics import aggregate_metrics, evaluate_single_question
from scripts.screen_goldset import (
    chunk_contains_reference_evidence,
    deduplicate_candidates,
    verify_verbatim_quote,
)


def test_alt_evidence_relevance_and_strict_vs_main():
    """Chunk matching alt_evidence gives full primary credit, 0 strict credit; cross-lingual modes differ."""
    q = {
        "q_id": "q_cl",
        "answerable": True,
        "language": "ru",
        "question_type": "cross_lingual",
        "evidence": [{"doc_id": "doc_en", "quote": "asynchronous learning format", "page": 3}],
        "alt_evidence": [{"doc_id": "doc_ru", "quote": "асинхронный формат обучения", "page": 3}],
        "pair_doc_id": "doc_ru",
    }
    chunks = {
        "c_ru": {"chunk_id": "c_ru", "doc_id": "doc_ru", "page_start": 3, "page_end": 3, "text": "В AITU используется асинхронный формат обучения."},
        "c_en": {"chunk_id": "c_en", "doc_id": "doc_en", "page_start": 3, "page_end": 3, "text": "AITU uses asynchronous learning format."},
        "c_other": {"chunk_id": "c_other", "doc_id": "doc_x", "page_start": 1, "page_end": 1, "text": "Unrelated chunk."},
    }
    # Rank 1 is the RU partner chunk (alt_evidence); rank 3 is the EN primary chunk
    hits = [
        {"chunk_id": "c_ru", "doc_id": "doc_ru", "rank": 1, "score": 0.95},
        {"chunk_id": "c_other", "doc_id": "doc_x", "rank": 2, "score": 0.50},
        {"chunk_id": "c_en", "doc_id": "doc_en", "rank": 3, "score": 0.40},
    ]
    res = evaluate_single_question(q, hits, chunks)
    # Primary (with alt_evidence): hit at rank 1
    assert res["recall@1"] == 1.0
    assert res["mrr@10"] == 1.0
    assert res["doc_recall@1"] == 1.0
    # Strict (primary evidence only): hit only at rank 3
    assert res["strict_recall@1"] == 0.0
    assert res["strict_recall@3"] == 1.0
    assert abs(res["strict_mrr@10"] - (1.0 / 3.0)) < 1e-6
    assert res["strict_doc_recall@1"] == 0.0

    agg = aggregate_metrics([res], n_boot=50, seed=42)
    assert agg["overall"]["recall@1"]["mean"] == 1.0
    assert agg["overall_strict"]["recall@1"]["mean"] == 0.0
    assert agg["cross_lingual_modes"]["n"] == 1
    assert agg["cross_lingual_modes"]["pair"]["mrr@10"] == 1.0
    assert abs(agg["cross_lingual_modes"]["source_only"]["mrr@10"] - (1.0 / 3.0)) < 1e-3


def test_screen_goldset_dedup_verbatim_and_exclude_ref():
    """Verify verbatim quote check, reference chunk exclusion, and candidate deduplication (<=6)."""
    assert verify_verbatim_quote("2 студента - 10 мин.", "Регламент:  2   студента - 10 мин.  на выступление") is True
    assert verify_verbatim_quote("придуманная цитата", "Регламент: 2 студента - 10 мин.") is False

    q_rec = {
        "q_id": "q1",
        "answerable": True,
        "evidence": [{"doc_id": "d1", "quote": "exact reference quote here", "page": 2}],
    }
    ref_chunk = {"chunk_id": "c_ref", "doc_id": "d1", "page": 2, "page_start": 2, "page_end": 2, "text": "Some text with exact reference quote here inside."}
    assert chunk_contains_reference_evidence(ref_chunk, q_rec) is True

    pair_hits = [
        {"chunk_id": "c_p1", "doc_id": "d1_pair", "page": 2, "text": "Partner chunk 1", "is_pair_doc": True},
        {"chunk_id": "c_p2", "doc_id": "d1_pair", "page": 3, "text": "Partner chunk 2", "is_pair_doc": True},
    ]
    hybrid_hits = [
        ref_chunk,  # must be excluded!
        {"chunk_id": "c_p1", "doc_id": "d1_pair", "page": 2, "text": "Partner chunk 1"},  # duplicate of pair_hits[0]!
        {"chunk_id": "c_h1", "doc_id": "d2", "page": 1, "text": "Other doc 1"},
        {"chunk_id": "c_h2", "doc_id": "d3", "page": 1, "text": "Other doc 2"},
        {"chunk_id": "c_h3", "doc_id": "d4", "page": 1, "text": "Other doc 3"},
        {"chunk_id": "c_h4", "doc_id": "d5", "page": 1, "text": "Other doc 4"},
        {"chunk_id": "c_h5", "doc_id": "d6", "page": 1, "text": "Other doc 5"},
    ]
    cands = deduplicate_candidates(hybrid_hits, pair_hits, q_rec, max_candidates=6)
    cids = [c["chunk_id"] for c in cands]
    assert len(cands) == 6
    assert "c_ref" not in cids
    assert len(set(cids)) == 6  # no duplicates
    assert cands[0]["chunk_id"] == "c_p1" and cands[0]["is_pair_doc"] is True


def test_review_server_alt_evidence_and_clean_export(tmp_path: Path, monkeypatch):
    """alt_evidence is saved and exported; automatic screening candidates are stripped from goldset_reviewed.jsonl."""
    import eval.review.serve as srv

    draft_p = tmp_path / "goldset_draft.jsonl"
    state_p = tmp_path / "goldset_review_state.jsonl"
    rev_p = tmp_path / "goldset_reviewed.jsonl"
    meta_p = tmp_path / "goldset_reviewed_meta.json"
    stats_p = tmp_path / "goldset_reviewed_stats.md"
    pass_p = tmp_path / "passages_index.jsonl"
    search_p = tmp_path / "corpus_search_index.jsonl"

    draft_rec = {
        "q_id": "q_0001",
        "question": "Тестовый вопрос?",
        "language": "ru",
        "question_type": "factoid",
        "answerable": True,
        "short_answer": "Ответ.",
        "evidence": [{"doc_id": "d1", "quote": "исходная цитата", "page": 1}],
        "source_passage_id": "d1__p_000",
        "review_status": "pending",
        "split": "test",
        "screening": {
            "other_valid_sources": [{"doc_id": "d2", "chunk_id": "c9", "page": 2, "answers": "yes", "quote": "авто кандидат", "is_pair_doc": True}],
        },
        "possible_alt_evidence": True,
        "answer_found_elsewhere": False,
        "quote_support_weak": True,
        "support_check": {"supported": "partial", "reason": "test"},
    }
    draft_p.write_text(json.dumps(draft_rec, ensure_ascii=False) + "\n", encoding="utf-8")
    pass_p.write_text(json.dumps({"passage_id": "d1__p_000", "doc_id": "d1", "text": "Текст с исходная цитата внутри."}) + "\n", encoding="utf-8")
    search_p.write_text("", encoding="utf-8")

    monkeypatch.setattr(srv, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(srv, "DRAFT_PATH", draft_p)
    monkeypatch.setattr(srv, "REVIEW_STATE_PATH", state_p)
    monkeypatch.setattr(srv, "REVIEWED_PATH", rev_p)
    monkeypatch.setattr(srv, "REVIEWED_META_PATH", meta_p)
    monkeypatch.setattr(srv, "REVIEWED_STATS_PATH", stats_p)
    monkeypatch.setattr(srv, "PASSAGES_PATH", pass_p)
    monkeypatch.setattr(srv, "SEARCH_INDEX_PATH", search_p)

    st = srv.ReviewState()
    human_alt = [{"doc_id": "d2", "quote": "подтверждённая человеком цитата", "page": 2}]
    st.save_review({"q_id": "q_0001", "review_status": "accepted", "alt_evidence": human_alt})
    meta = st.export_reviewed()

    assert meta["total_exported"] == 1
    assert len(meta["sha256"]) == 64
    exported = [json.loads(ln) for ln in rev_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(exported) == 1
    rec = exported[0]
    assert rec["alt_evidence"] == human_alt
    # Automatic screening fields must NEVER leak into exported goldset_reviewed.jsonl
    for forbidden in ("screening", "support_check", "possible_alt_evidence", "answer_found_elsewhere", "quote_support_weak"):
        assert forbidden not in rec


def test_org_name_in_corpus_detection():
    """org_name_in_corpus detects present org names/aliases with word boundaries and allows truly out-of-corpus orgs."""
    from scripts.make_out_of_corpus_questions import normalize_for_org_search, org_name_in_corpus

    corpus = normalize_for_org_search(
        "Настоящая политика применяется в ТОО Astana IT University (AITU) и АО НК КазМунайГаз. "
        "Также упоминается категория «енуклеация» в медицинском тексте."
    )
    assert org_name_in_corpus(["Astana IT University"], corpus) == "Astana IT University"
    assert org_name_in_corpus(["КМГ", "КазМунайГаз"], corpus) == "КазМунайГаз"
    # Out-of-corpus orgs must NOT match (and 'ЕНУ' must NOT falsely match 'енуклеация')
    assert org_name_in_corpus(["ЕНУ им. Л.Н. Гумилёва", "ЕНУ"], corpus) is None
    assert org_name_in_corpus(["Kaspi Bank", "Kaspi.kz"], corpus) is None
    assert org_name_in_corpus(["KIMEP University", "КИМЭП"], corpus) is None


def test_group_screening_candidates_ordering_and_tiers():
    """group_screening_candidates splits yes/partial and orders pair_doc -> same_doc -> other_doc."""
    from eval.review.serve import group_screening_candidates

    doc_meta = {
        "d1": {"title": "Doc 1"},
        "d1_pair": {"title": "Doc 1 Pair"},
        "d2": {"title": "Other Doc 2"},
    }
    item = {
        "screening": {
            "other_valid_sources": [
                {"doc_id": "d2", "answers": "yes", "quote": "q_other", "is_pair_doc": False},
                {"doc_id": "d1", "answers": "yes", "quote": "q_same", "is_pair_doc": False},
                {"doc_id": "d1_pair", "answers": "yes", "quote": "q_pair", "is_pair_doc": True},
                {"doc_id": "d2", "answers": "partial", "quote": "q_part", "is_pair_doc": False},
            ]
        }
    }
    res = group_screening_candidates(item, primary_doc_id="d1", doc_meta=doc_meta)
    assert res["screening_tier"] == "yes_alt"
    assert [x["relation"] for x in res["yes_candidates"]] == ["pair_doc", "same_doc", "other_doc"]
    assert res["yes_candidates"][0]["relation_label"] == "парный документ"
    assert res["yes_candidates"][1]["relation_label"] == "тот же документ"
    assert "другой документ" in res["yes_candidates"][2]["relation_label"]
    assert len(res["partial_candidates"]) == 1

    # Partial-only item
    res_part = group_screening_candidates(
        {"screening": {"other_valid_sources": [{"doc_id": "d2", "answers": "partial", "quote": "x", "is_pair_doc": False}]}},
        primary_doc_id="d1",
        doc_meta=doc_meta,
    )
    assert res_part["screening_tier"] == "partial_only"
    assert res_part["yes_candidates"] == []

    # Empty item
    res_none = group_screening_candidates({"screening": {"other_valid_sources": []}}, primary_doc_id="d1", doc_meta=doc_meta)
    assert res_none["screening_tier"] == "none"


def test_accept_all_yes_verifies_verbatim_and_appends_alt_evidence(tmp_path: Path, monkeypatch):
    """accept_all_yes_alternatives verifies verbatim quotes against corpus_search_index and skips unverified ones."""
    import eval.review.serve as srv

    draft_p = tmp_path / "goldset_draft.jsonl"
    state_p = tmp_path / "goldset_review_state.jsonl"
    pass_p = tmp_path / "passages_index.jsonl"
    search_p = tmp_path / "corpus_search_index.jsonl"

    draft_rec = {
        "q_id": "q_0010",
        "question": "Q?",
        "language": "ru",
        "question_type": "factoid",
        "answerable": True,
        "evidence": [{"doc_id": "d1", "quote": "ref", "page": 1}],
        "screening": {
            "other_valid_sources": [
                {"doc_id": "d2", "answers": "yes", "quote": "точная цитата из d2", "page": 3, "is_pair_doc": True},
                {"doc_id": "d3", "answers": "yes", "quote": "несуществующая цитата", "page": 1, "is_pair_doc": False},
                {"doc_id": "d2", "answers": "partial", "quote": "точная цитата из d2", "page": 3, "is_pair_doc": True},
            ]
        },
    }
    draft_p.write_text(json.dumps(draft_rec, ensure_ascii=False) + "\n", encoding="utf-8")
    pass_p.write_text("", encoding="utf-8")
    search_p.write_text(
        json.dumps({"doc_id": "d2", "page": 3, "text": "В документе d2 есть точная цитата из d2 и всё."}, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    monkeypatch.setattr(srv, "EVAL_DIR", tmp_path)
    monkeypatch.setattr(srv, "DRAFT_PATH", draft_p)
    monkeypatch.setattr(srv, "REVIEW_STATE_PATH", state_p)
    monkeypatch.setattr(srv, "PASSAGES_PATH", pass_p)
    monkeypatch.setattr(srv, "SEARCH_INDEX_PATH", search_p)

    st = srv.ReviewState()
    out = st.accept_all_yes_alternatives("q_0010")
    assert out["added"] == 1
    assert out["skipped_unverified"] == 1
    assert len(out["item"]["alt_evidence"]) == 1
    assert out["item"]["alt_evidence"][0]["doc_id"] == "d2"
