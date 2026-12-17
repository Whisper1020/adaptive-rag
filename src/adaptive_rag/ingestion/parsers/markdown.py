import re
from collections.abc import Iterator
from pathlib import Path

from ...schemas.document import Chunk, Document
from ..chunking import make_document, windows
from ..cleaning import normalize

_HEADING = re.compile(r"^#{1,3}\s+(.*)$")
_DOCUMENT_TITLE = re.compile(r"^#[ \t]+(.+)$", re.MULTILINE)


def _sections(text: str) -> Iterator[tuple[str, str]]:
    """Flush the preceding section at each heading, then the last one at EOF."""
    section = "body"
    lines = []
    for line in text.splitlines():
        if match := _HEADING.match(line):
            if lines:
                yield section, "\n".join(lines)
                lines.clear()
            section = match[1].strip()
        else:
            lines.append(line)
    if lines:
        yield section, "\n".join(lines)


def parse_markdown(text: str, *, source: str) -> Document:
    """Parse the first H1 as the display title, keeping file identity separate."""
    heading = _DOCUMENT_TITLE.search(text)
    title = normalize(heading[1], join_lines=False) if heading else ""
    return make_document(source, title, text)


def split_markdown(document: Document) -> list[Chunk]:
    chunks = []
    for heading, body in _sections(document.content):
        section = normalize(heading, join_lines=False) or heading
        for piece in windows(body):
            content = normalize(piece, join_lines=True)
            if content:
                chunks.append(
                    Chunk(
                        document_id=document.document_id,
                        chunk_index=len(chunks),
                        source=document.source,
                        title=document.title,
                        category=document.category,
                        section=section,
                        content=content,
                    )
                )
    return chunks


def chunk_markdown(text: str, *, source: str) -> list[Chunk]:
    """Split one Markdown file given its path relative to the knowledge base."""
    return split_markdown(parse_markdown(text, source=source))


class MarkdownParser:
    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        document = parse_markdown(
            path.read_text(encoding="utf-8-sig"), source=path.name
        )
        return document, split_markdown(document)
