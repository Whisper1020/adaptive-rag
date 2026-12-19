"""Synchronous retrieval contract shared by all candidate sources."""

from dataclasses import dataclass
from typing import Literal, Protocol

from ..config import TextMode
from ..schemas.document import Chunk


@dataclass(frozen=True, slots=True)
class Hit:
    chunk: Chunk
    score: float
    rank: int
    source: Literal["dense", "bm25", "rrf", "rerank"] = "dense"


class Retriever(Protocol):
    def search(self, query: str, top_k: int) -> list[Hit]: ...


def index_text(chunk: Chunk, mode: TextMode) -> str:
    if mode == "body":
        return chunk.content
    if mode == "section":
        return chunk.section_text
    if mode == "full":
        return chunk.retrieval_text
    raise ValueError("无效的检索文本模式")


def validate_query(query: str, top_k: int) -> None:
    if not query.strip() or top_k <= 0:
        raise ValueError("查询不能为空，top_k 必须大于零")


def describe(hits: list[Hit]) -> list[dict]:
    return [
        dict(id=h.chunk.chunk_id, rank=h.rank, score=h.score, source=h.source)
        for h in hits
    ]
