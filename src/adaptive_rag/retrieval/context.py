"""Budget the actual evidence string, prioritizing hits over extra siblings."""

import json
from dataclasses import dataclass

from ..config import Settings
from ..schemas.document import Chunk
from .ingest import Corpus
from .vector import Hit


@dataclass(frozen=True, slots=True)
class Context:
    text: str
    evidence: tuple[Chunk, ...]
    skipped_ids: tuple[str, ...] = ()


def _render(chunk: Chunk) -> str:
    return json.dumps(
        dict(
            id=chunk.chunk_id,
            title=chunk.title,
            section=chunk.section,
            page=chunk.page,
            content=chunk.content,
        ),
        ensure_ascii=False,
    )


def build_context(corpus: Corpus, hits: list[Hit], settings: Settings) -> Context:
    candidates = [hit.chunk for hit in hits]
    if settings.context == "parent":
        # Keep a citable ID on each expanded passage. Limit long files to the
        # hit section instead of feeding an entire manual into the prompt.
        for parent in corpus.expand_parents(c.chunk_id for c in candidates):
            doc = parent.document
            siblings = [
                c for c in corpus.chunks.values() if c.parent_id == doc.document_id
            ]
            matched = [corpus.chunks[i] for i in parent.matched_chunk_ids]
            if len(doc.content) > settings.max_context_chars:
                scopes = {(c.section, c.page) for c in matched}
                siblings = [c for c in siblings if (c.section, c.page) in scopes]
                siblings.sort(
                    key=lambda c: min(
                        abs(c.chunk_index - m.chunk_index) for m in matched
                    )
                )
            candidates.extend(siblings)

    kept: dict[str, Chunk] = {}
    lines = []
    skipped = []
    remaining = settings.max_context_chars
    for chunk in candidates:
        if chunk.chunk_id in kept:
            continue
        line = _render(chunk)
        cost = len(line) + int(bool(lines))
        if cost > remaining:
            skipped.append(chunk.chunk_id)
            continue
        kept[chunk.chunk_id] = chunk
        lines.append(line)
        remaining -= cost
    return Context(
        "\n".join(lines), tuple(kept.values()), tuple(dict.fromkeys(skipped))
    )
