"""One retrieval pass and optional generation. Build once for many questions."""

import asyncio
from dataclasses import dataclass, replace

from .config import ContextMode, Settings
from .generation.answer import generate_answer
from .providers.base import Embedder, LanguageModel
from .retrieval.context import Context, build_context
from .retrieval.ingest import Corpus
from .retrieval.vector import Hit, VectorIndex
from .schemas.answer import Answer
from .schemas.document import Chunk


@dataclass(frozen=True, slots=True)
class Result:
    hits: list[Hit]
    context: Context
    answer: Answer | None

    @property
    def citations(self) -> list[Chunk]:
        if self.answer is None:
            return []
        evidence = {c.chunk_id: c for c in self.context.evidence}
        return [evidence[i] for i in self.answer.citation_chunk_ids]


class RAGPipeline:
    def __init__(
        self,
        corpus: Corpus,
        embedder: Embedder,
        model: LanguageModel | None = None,
        settings: Settings = Settings(),
    ):
        self.corpus = corpus
        self.settings = settings
        self.model = model
        self.index = VectorIndex(corpus, embedder, settings.text_mode)

    async def ask(
        self, query: str, *, context_mode: ContextMode | None = None
    ) -> Result:
        settings = (
            self.settings
            if context_mode is None
            else replace(self.settings, context=context_mode)
        )
        hits = await asyncio.to_thread(self.index.search, query.strip(), settings.top_k)
        context = build_context(self.corpus, hits, settings)
        answer = None
        if self.model is not None:
            answer = await generate_answer(self.model, query.strip(), context)
        return Result(hits, context, answer)
