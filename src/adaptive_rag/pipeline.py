"""One question, independent recall lists, optional refinement and generation."""

import asyncio
from dataclasses import dataclass, field, replace
from time import perf_counter

from .config import ContextMode, Settings
from .generation.answer import generate_answer
from .providers.base import Embedder, LanguageModel
from .providers.embeddings import BGE
from .providers.reranker import CrossEncoderScorer, PairScorer
from .retrieval.base import Hit, Retriever, describe, validate_query
from .retrieval.bm25 import BM25Index
from .retrieval.context import Context, build_context
from .retrieval.fusion import merge_queries
from .retrieval.hybrid import HybridRetriever, Recall
from .retrieval.ingest import Corpus
from .retrieval.query_rewrite import QueryRewriter
from .retrieval.reranker import rerank
from .retrieval.vector import VectorIndex
from .schemas.answer import Answer
from .schemas.document import Chunk


@dataclass(frozen=True, slots=True)
class Result:
    hits: list[Hit]
    context: Context
    answer: Answer | None
    trace: dict = field(default_factory=dict, compare=False)

    @property
    def citations(self) -> list[Chunk]:
        if self.answer is None:
            return []
        evidence = {c.chunk_id: c for c in self.context.evidence}
        return [evidence[i] for i in self.answer.citation_chunk_ids]


def build_index(
    corpus: Corpus, embedder: Embedder | None, settings: Settings
) -> Retriever:
    def lexical():
        return BM25Index(
            corpus, settings.text_mode, k1=settings.bm25_k1, b=settings.bm25_b
        )

    def dense():
        encoder = embedder if embedder is not None else BGE(offline=settings.offline)
        return VectorIndex(corpus, encoder, settings.text_mode)

    if settings.retriever == "bm25":
        return lexical()
    if settings.retriever == "dense":
        return dense()
    return HybridRetriever.build(dense, lexical, settings.rrf_k)


def _ms(start: float) -> float:
    return (perf_counter() - start) * 1000


def _model_name(provider: object) -> str:
    return getattr(provider, "model_name", type(provider).__name__)


class RAGPipeline:
    def __init__(
        self,
        corpus: Corpus,
        embedder: Embedder | None = None,
        model: LanguageModel | None = None,
        settings: Settings = Settings(),
        *,
        retriever: Retriever | None = None,
        rewrite_model: LanguageModel | None = None,
        scorer: PairScorer | None = None,
    ):
        self.corpus = corpus
        self.settings = settings
        self.model = None if settings.offline else model
        self.rewriter = QueryRewriter(
            None if settings.offline else (rewrite_model or model)
        )
        self.index = (
            retriever
            if retriever is not None
            else build_index(corpus, embedder, settings)
        )
        self.scorer = scorer if scorer is not None else CrossEncoderScorer(settings)

    def _recall(self, query: str) -> Recall:
        s = self.settings
        if isinstance(self.index, HybridRetriever):
            return self.index.recall(query, s.recall_k)
        recall = Recall(query)
        # Keep Phase 1 --top-k values above 8 working for standalone retrieval.
        recall.run(s.retriever, self.index, max(s.top_k, s.recall_k))
        recall.hits = recall.stages[s.retriever]
        return recall

    async def retrieve(
        self,
        query: str,
        *,
        rewriter: QueryRewriter | None = None,
        allow_rewrite: bool = True,
    ) -> tuple[list[Hit], dict]:
        """Retrieve only. A feedback round supplies its own query without nested rewrites."""
        s = self.settings
        rewriter = rewriter or self.rewriter
        query = query.strip()
        validate_query(query, s.top_k)
        start = perf_counter()
        timings = dict.fromkeys(
            (
                "rewrite",
                "dense",
                "bm25",
                "rrf",
                "merge",
                "rerank",
                "context",
                "generation",
            ),
            0.0,
        )
        failures: list[str] = []
        queries = [query]
        models = {}
        if s.rewrite and allow_rewrite:
            if s.offline:
                failures.append("rewrite: offline")
            else:
                if rewriter.model is not None and s.max_queries > 1:
                    models["rewrite"] = _model_name(rewriter.model)
                rewriting = await rewriter.rewrite(query, s.max_queries)
                queries = rewriting.queries
                if rewriting.reason:
                    failures.append(rewriting.reason)
                timings["rewrite"] = _ms(start)
        runs = []
        batches = []
        for q in queries:
            recall = await asyncio.to_thread(self._recall, q)
            for stage, ms in recall.ms.items():
                timings[stage] = timings.get(stage, 0.0) + ms
            failures.extend(recall.failures)
            batches.append(recall.hits)
            runs.append(
                dict(
                    query=q,
                    ms=recall.ms,
                    cache=getattr(recall, "cache_status", "off"),
                    backend=getattr(recall, "backend", None),
                    failures=recall.failures,
                    **{name: describe(hits) for name, hits in recall.stages.items()},
                )
            )
        if any("dense" in run for run in runs):
            dense = (
                self.index.dense
                if isinstance(self.index, HybridRetriever)
                else self.index
            )
            if isinstance(dense, VectorIndex):
                models["dense"] = _model_name(dense.embedder)

        t = perf_counter()
        merged, origins = merge_queries(batches)
        timings["merge"] = _ms(t)
        ranked = merged
        if s.rerank and merged:
            t = perf_counter()
            models["rerank"] = type(self.scorer).__name__
            try:
                ranked = await asyncio.to_thread(
                    rerank, query, merged, self.scorer, s.text_mode
                )
            except Exception as exc:
                failures.append(f"rerank: {type(exc).__name__}")
            timings["rerank"] = _ms(t)
        hits = ranked[: s.top_k]
        timings["retrieval"] = _ms(start)
        trace = dict(
            original=query,
            queries=queries,
            runs=runs,
            merged=describe(merged),
            origins=origins,
            reranked=describe(ranked) if ranked is not merged else None,
            final=describe(hits),
            models=models,
            failures=failures,
            ms=timings,
        )
        if "rerank" in models and isinstance(self.scorer, CrossEncoderScorer):
            trace["reranker"] = dict(
                model=s.reranker_model,
                device=s.reranker_device,
                load_ms=self.scorer.load_ms,
            )
        return hits, trace

    async def ask(
        self, query: str, *, context_mode: ContextMode | None = None
    ) -> Result:
        s = (
            self.settings
            if context_mode is None
            else replace(self.settings, context=context_mode)
        )
        start = perf_counter()
        query = query.strip()
        hits, trace = await self.retrieve(query)
        timings = trace["ms"]
        models = trace["models"]
        t = perf_counter()
        context = build_context(self.corpus, hits, s)
        timings["context"] = _ms(t)
        answer = None
        if self.model is not None:
            t = perf_counter()
            if context.evidence:
                models["generation"] = _model_name(self.model)
            answer = await generate_answer(self.model, query, context)
            timings["generation"] = _ms(t)
        timings["total"] = _ms(start)
        trace["evidence_ids"] = [c.chunk_id for c in context.evidence]
        return Result(hits, context, answer, trace)
