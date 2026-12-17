"""Exact cosine search. Chunk rows and their vectors share one stable order."""

from dataclasses import dataclass

import numpy as np

from ..config import TextMode
from ..providers.base import Embedder
from ..schemas.document import Chunk
from .ingest import Corpus


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int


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
        field = {
            "body": "content",
            "section": "section_text",
            "full": "retrieval_text",
        }[mode]
        texts = [getattr(c, field) for c in self.chunks]
        self.matrix = _unit_rows(embedder.encode(texts), len(texts))

    def search(self, query: str, top_k: int = 5) -> list[Hit]:
        if not query.strip() or top_k <= 0:
            raise ValueError("查询不能为空，top_k 必须大于零")
        vector = _unit_rows(self.embedder.encode([query]), 1)[0]
        if self.matrix.shape[1] != vector.size:
            raise ValueError("查询和索引的向量维度不同")
        scores = self.matrix @ vector
        order = np.argsort(-scores, kind="stable")[:top_k]
        return [
            Hit(self.chunks[i], float(scores[i]), rank)
            for rank, i in enumerate(order, 1)
        ]
