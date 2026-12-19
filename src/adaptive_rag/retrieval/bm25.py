"""Lexical retrieval. A real match may have zero or negative BM25 score."""

from rank_bm25 import BM25Okapi

from ..config import TextMode
from .base import Hit, index_text, validate_query
from .ingest import Corpus
from .tokenizer import tokenize


class BM25Index:
    def __init__(
        self,
        corpus: Corpus,
        mode: TextMode = "section",
        *,
        k1: float = 1.5,
        b: float = 0.75,
    ):
        self.chunks = tuple(corpus.chunks.values())
        if not self.chunks:
            raise ValueError("知识库没有可检索片段")
        if not 0 < k1 < float("inf") or not 0 <= b <= 1:
            raise ValueError("无效的 BM25 参数")
        docs = [tokenize(index_text(c, mode)) for c in self.chunks]
        # Empty rows contribute no terms and can cause division by zero at b=1.
        self.rows = [i for i, terms in enumerate(docs) if terms]
        self.engine = (
            BM25Okapi([docs[i] for i in self.rows], k1=k1, b=b) if self.rows else None
        )

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        validate_query(query, top_k)
        terms = tokenize(query)
        if not terms or self.engine is None:
            return []
        scores = self.engine.get_scores(terms)
        wanted = set(terms)
        matches = [
            i
            for i, counts in enumerate(self.engine.doc_freqs)
            if not wanted.isdisjoint(counts)
        ]
        matches.sort(key=lambda i: -scores[i])
        return [
            Hit(self.chunks[self.rows[i]], float(scores[i]), rank, "bm25")
            for rank, i in enumerate(matches[:top_k], 1)
        ]
