import math

import numpy as np
import pytest

from adaptive_rag.config import Settings
from adaptive_rag.retrieval import load_corpus
from adaptive_rag.retrieval.base import Hit, Retriever
from adaptive_rag.retrieval.bm25 import BM25Index
from adaptive_rag.retrieval.fusion import merge_queries, reciprocal_rank_fusion
from adaptive_rag.retrieval.hybrid import HybridRetriever
from adaptive_rag.retrieval.tokenizer import tokenize
from adaptive_rag.retrieval.vector import Hit as LegacyHit


def corpus_at(tmp_path, *texts):
    for i, text in enumerate(texts):
        (tmp_path / f"doc{i}.md").write_text(text, encoding="utf8")
    return load_corpus(tmp_path)


def test_chinese_code_model_number():
    tokens = tokenize("新疆，IPHONE 15 Pro！型号 XZ-11，NEW10满５９元，3.5。")
    assert {"新疆", "iphone", "15", "pro", "xz-11", "new10", "59", "3.5"} <= set(tokens)
    assert tokenize("  …,！？💡。 ") == []


@pytest.mark.parametrize(
    "mode, matches", [("body", False), ("section", True), ("full", True)]
)
def test_bm25_text_modes(tmp_path, mode, matches):
    db = corpus_at(tmp_path, "# 优惠券\n## NEW10\n满59元减10元", "## 退款\n退款流程")
    bm: Retriever = BM25Index(db, mode)
    assert bool(bm.search("New10", 1)) == matches
    assert bool(bm.search("优惠券", 10)) == (mode == "full")
    hits = bm.search("59", 20)
    assert len(hits) == 1 and hits[0].rank == 1 and hits[0].source == "bm25"
    assert bm.search("XYZ8765", 10) == []
    assert bm.search("，", 5) == []
    with pytest.raises(ValueError):
        bm.search("  ", 1)
    with pytest.raises(ValueError):
        bm.search("59", 0)


def test_empty_corpus_and_empty_postings(tmp_path):
    with pytest.raises(ValueError):
        BM25Index(load_corpus(tmp_path))
    assert BM25Index(corpus_at(tmp_path, "！！！")).search("test") == []


def test_match_zero_and_negative_idf(tmp_path):
    zero = BM25Index(corpus_at(tmp_path, "XYZ", "ABC"))
    hits = zero.search("xyz")
    assert len(hits) == 1 and hits[0].score == 0
    (tmp_path / "single").mkdir()
    negative = BM25Index(corpus_at(tmp_path / "single", "XYZ"))
    assert negative.search("xyz")[0].score < 0
    assert negative.search("missing") == []


def test_bm25_tie_and_custom_params(tmp_path):
    bm = BM25Index(corpus_at(tmp_path, "NEW10 aaa", "NEW10 bbb"), k1=2, b=0)
    assert bm.engine.k1 == 2 and bm.engine.b == 0
    assert [h.chunk.source for h in bm.search("NEW10")] == ["doc0.md", "doc1.md"]
    assert bm.search("NEW10", 1) == bm.search("NEW10", 2)[:1]


@pytest.fixture
def ranked(tmp_path):
    a, b, c = corpus_at(tmp_path, "a", "b", "c").chunks.values()
    return [Hit(a, 0.0001, 1), Hit(b, 0.0, 2)], [
        Hit(c, 900.0, 1, "bm25"),
        Hit(b, -2, 2, "bm25"),
    ]


def test_rrf_scores_duplicates_stable_tie(ranked):
    dense, bm = ranked
    assert LegacyHit is Hit
    hits = reciprocal_rank_fusion([dense, bm], 60)
    assert [h.chunk for h in hits] == [dense[1].chunk, dense[0].chunk, bm[0].chunk]
    assert [h.score for h in hits] == pytest.approx([2 / 62, 1 / 61, 1 / 61])
    assert [h.rank for h in hits] == [1, 2, 3]
    assert {h.source for h in hits} == {"rrf"}
    assert reciprocal_rank_fusion([]) == []
    assert reciprocal_rank_fusion([dense + dense, bm]) == hits
    with pytest.raises(ValueError):
        reciprocal_rank_fusion([dense], 0)


def test_first_query_order_and_provenance(ranked):
    dense, bm = ranked
    hits, origins = merge_queries([dense, bm])
    assert [h.chunk for h in hits] == [dense[0].chunk, dense[1].chunk, bm[0].chunk]
    assert [h.rank for h in hits] == [1, 2, 3]
    assert origins[dense[1].chunk.chunk_id] == [1, 2]


class Stub:
    def __init__(self, hits=None):
        self.hits = hits
        self.calls = []

    def search(self, query, top_k):
        self.calls.append((query, top_k))
        if self.hits is None:
            raise OSError("sensitive details")
        return self.hits[:top_k]


def test_hybrid_recall_cap_and_trace(ranked):
    dense, bm = map(Stub, ranked)
    index = HybridRetriever(dense, bm)
    recall = index.recall("q", 2)
    assert len(recall.hits) == 2
    assert recall.stages == dict(dense=ranked[0], bm25=ranked[1], rrf=recall.hits)
    assert dense.calls == bm.calls == [("q", 2)]
    assert index.search("q", 2) == recall.hits


@pytest.mark.parametrize("failed", [0, 1])
def test_hybrid_one_error(ranked, failed):
    routes = list(map(Stub, ranked))
    routes[failed] = Stub()
    recall = HybridRetriever(*routes).recall("q", 8)
    assert len(recall.hits) == 2 and recall.failures == [
        ("dense", "bm25")[failed] + ": OSError"
    ]
    assert math.isclose(recall.hits[0].score, 1 / 61)


def test_both_failed_vs_no_matches():
    assert HybridRetriever(Stub([]), Stub([])).search("q") == []
    assert HybridRetriever(Stub(), Stub([])).recall("q", 8).failures
    with pytest.raises(RuntimeError, match="两路"):
        HybridRetriever(Stub(), Stub()).search("q")


@pytest.mark.parametrize(
    "kwargs",
    [
        {"recall_k": 0},
        {"rrf_k": 0},
        {"max_queries": 5},
        {"bm25_b": 1.1},
        {"bm25_k1": np.nan},
        {"reranker_max_length": 0},
        {"reranker_batch_size": 0},
        {"retriever": "oops"},
    ],
)
def test_settings_bounds(kwargs):
    with pytest.raises(ValueError):
        Settings(**kwargs)
