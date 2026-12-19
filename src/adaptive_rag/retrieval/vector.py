"""Exact cosine search. Chunk rows and their vectors share one stable order."""

import numpy as np

from ..config import TextMode
from ..providers.base import Embedder
from .base import Hit, index_text, validate_query
from .ingest import Corpus


def _unit_rows(raw: np.ndarray, rows: int) -> np.ndarray:
    matrix = np.asarray(raw, dtype=np.float32)
    if matrix.ndim != 2 or len(matrix) != rows or not matrix.shape[1]:
        raise ValueError("向量形状与文本数量不匹配")
    norm = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm == 0):
        raise ValueError("向量包含非有限值或零向量")
    return matrix / norm


class VectorIndex:
    def __init__(self, corpus: Corpus, embedder: Embedder, mode: TextMode = "section"):
        self.embedder = embedder
        self.chunks = tuple(corpus.chunks.values())
        if not self.chunks:
            raise ValueError("知识库没有可检索片段")
        texts = [index_text(c, mode) for c in self.chunks]
        self.matrix = _unit_rows(embedder.encode(texts), len(texts))

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        validate_query(query, top_k)
        vector = _unit_rows(self.embedder.encode([query]), 1)[0]
        if self.matrix.shape[1] != vector.size:
            raise ValueError("查询和索引的向量维度不同")
        scores = self.matrix @ vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            Hit(self.chunks[i], float(scores[i]), rank)
            for rank, i in enumerate(order, 1)
        ]
