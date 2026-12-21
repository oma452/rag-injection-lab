from injlab.retrieval import BM25, hybrid_search, reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]], k=60)
    ids = [d for d, _ in fused]
    assert ids[:2] == ["a", "b"] or ids[:2] == ["b", "a"]
    assert ids[-1] in ("c", "d")
    scores = dict(fused)
    assert scores["a"] == scores["b"]  # symmetric ranks 1+2 vs 2+1


def test_rrf_single_ranking_keeps_order():
    assert [d for d, _ in reciprocal_rank_fusion([["x", "y", "z"]])] == ["x", "y", "z"]


def test_bm25_finds_relevant_doc():
    docs = [
        {"id": "1", "text": "the cat sat on the mat"},
        {"id": "2", "text": "failed password for root from 203.0.113.7"},
        {"id": "3", "text": "quarterly revenue grew in europe"},
    ]
    bm25 = BM25(docs)
    assert bm25.search("failed password root")[0][0] == "2"
    assert hybrid_search("cat mat", bm25, top_k=1) == ["1"]
