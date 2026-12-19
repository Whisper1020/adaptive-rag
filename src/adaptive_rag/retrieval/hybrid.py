"""Keep diagnostics per request, never on the shared index."""

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from time import perf_counter

from .base import Hit, Retriever, validate_query
from .fusion import reciprocal_rank_fusion


@dataclass
class Recall:
    query: str
    hits: list[Hit] = field(default_factory=list)
    stages: dict[str, list[Hit]] = field(default_factory=dict)
    ms: dict[str, float] = field(default_factory=dict)
    failures: list[str] = field(default_factory=list)

    def run(self, name: str, index: Retriever, k: int):
        start = perf_counter()
        try:
            self.stages[name] = index.search(self.query, k)
        finally:
            self.ms[name] = (perf_counter() - start) * 1000


@dataclass
class _Unavailable:
    reason: str

    def search(self, query: str, top_k: int) -> list[Hit]:
        raise RuntimeError(self.reason)


class HybridRetriever:
    def __init__(self, dense: Retriever, bm25: Retriever, rrf_k: int = 60):
        if rrf_k <= 0:
            raise ValueError("rrf_k 必须大于零")
        self.dense, self.bm25, self.rrf_k = dense, bm25, rrf_k

    @classmethod
    def build(
        cls, dense: Callable[[], Retriever], bm25: Callable[[], Retriever], rrf_k: int
    ):
        def attempt(factory):
            try:
                return factory()
            except Exception as exc:
                return _Unavailable(f"index init {type(exc).__name__}")

        return cls(attempt(dense), attempt(bm25), rrf_k)

    def recall(self, query: str, top_k: int) -> Recall:
        validate_query(query, top_k)
        result = Recall(query)
        for name, index in (("dense", self.dense), ("bm25", self.bm25)):
            try:
                result.run(name, index, top_k)
            except Exception as exc:
                detail = (
                    index.reason
                    if isinstance(index, _Unavailable)
                    else type(exc).__name__
                )
                reason = f"{name}: {detail}"
                logging.getLogger(__name__).warning("检索分支失败 %s", reason)
                result.failures.append(reason)
        if not result.stages:
            raise RuntimeError("两路检索均失败 " + ", ".join(result.failures))
        start = perf_counter()
        result.hits = reciprocal_rank_fusion(list(result.stages.values()), self.rrf_k)[
            :top_k
        ]
        result.stages["rrf"] = result.hits
        result.ms["rrf"] = (perf_counter() - start) * 1000
        return result

    def search(self, query: str, top_k: int = 8) -> list[Hit]:
        return self.recall(query, top_k).hits
