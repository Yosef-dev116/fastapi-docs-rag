"""Pure retrieval checks. OpenAI and Chroma are not called."""

from rank_bm25 import BM25Okapi

import retrieval


def test_item_in_both_lists_ranks_first():
    fused = retrieval.reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "d"]])
    assert fused[0] == "b"


def test_single_list_keeps_its_order():
    assert retrieval.reciprocal_rank_fusion([["top", "lower"]]) == ["top", "lower"]


def test_k_dampens_a_lone_first_place():
    # k=60 is the constant the module documents. A lone rank-1 item must not
    # outscore an item that is rank-1 in one list and rank-2 in the other.
    both = retrieval.reciprocal_rank_fusion([["shared", "only-a"], ["shared"]], k=60)
    assert both[0] == "shared"


def test_sparse_search_prefers_keyword_overlap(monkeypatch):
    chunks = [
        {"content": "background tasks run after the response"},
        {"content": "dependency injection provides shared resources"},
        {"content": "dependency injection with yield"},
    ]
    retrieval._chunks = chunks
    retrieval._bm25 = BM25Okapi([c["content"].lower().split() for c in chunks])
    monkeypatch.setattr(retrieval, "_ensure_loaded", lambda: None)

    ids = retrieval.sparse_search("dependency injection yield", top_k=2)

    assert ids[0] == "chunk-2"
    assert "chunk-0" not in ids
