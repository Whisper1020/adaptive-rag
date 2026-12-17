"""Read the top-level Markdown policies in deterministic order."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from .chunking import Chunk, Document, parse_markdown, split_markdown


@dataclass(frozen=True, slots=True)
class ParentHit:
    document: Document
    matched_chunk_ids: tuple[str, ...]


@dataclass(slots=True)
class Corpus:
    """Index children for retrieval and keep short parent policies for context."""

    documents: dict[str, Document]
    chunks: dict[str, Chunk]

    def expand_parents(self, chunk_ids: Iterable[str]) -> list[ParentHit]:
        """Group ranked hits by first appearance. Unknown IDs raise KeyError."""
        matches: dict[str, list[str]] = {}
        for chunk_id in dict.fromkeys(chunk_ids):
            parent_id = self.chunks[chunk_id].parent_id
            matches.setdefault(parent_id, []).append(chunk_id)
        return [
            ParentHit(self.documents[parent_id], tuple(ids))
            for parent_id, ids in matches.items()
        ]


def load_corpus(directory: Path) -> Corpus:
    """Keep full parents independently of the deduplicated child index."""
    documents: dict[str, Document] = {}
    chunks: dict[str, Chunk] = {}
    seen: set[str] = set()
    for path in sorted(directory.iterdir()):
        if (
            path.name.startswith(".")
            or path.suffix.lower() != ".md"
            or not path.is_file()
        ):
            continue
        text = path.read_text(encoding="utf-8-sig")
        document = parse_markdown(text, source=path.name)
        if document.document_id in documents:
            raise ValueError(f"Duplicate document ID for {path.name}")
        documents[document.document_id] = document
        for chunk in split_markdown(document):
            if chunk.content in seen:
                continue
            seen.add(chunk.content)
            chunks[chunk.chunk_id] = chunk
    return Corpus(documents, chunks)


def load_knowledge(directory: Path) -> list[Chunk]:
    """Return the ordered child passages without retaining the parent index."""
    return list(load_corpus(directory).chunks.values())
