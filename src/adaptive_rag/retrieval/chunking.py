"""Split policy Markdown into citable passages. See NOTICE.md for provenance."""

import hashlib
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import PurePosixPath

MAX_CHUNK_CHARS = 500
OVERLAP_CHARS = 60
_HEADING = re.compile(r"^#{1,3}\s+(.*)$")
_DOCUMENT_TITLE = re.compile(r"^#[ \t]+(.+)$", re.MULTILINE)
_INVISIBLE = str.maketrans("", "", "\u200b\u200c\u200d\ufeff\u00ad")

# Match installment before install. Keep the upstream category names.
_PREFIXES = {
    "return_policy": ("return_", "exchange_", "missing_", "refund_"),
    "shipping": ("shipping", "logistics", "pickup", "cross_border"),
    "warranty": ("warranty", "repair"),
    "coupon": ("coupon", "promo", "gift_card", "live_"),
    "payment": ("installment", "payment", "invoice"),
    "product": ("size_", "product_", "install", "restock", "packaging"),
    "account": ("account", "privacy", "membership", "points_"),
    "aftersale": ("complaint", "handoff", "aftersale", "price_protect"),
}


@dataclass(frozen=True, slots=True)
class Document:
    """One complete policy, retained before windowing and deduplication."""

    document_id: str
    source: str
    title: str
    category: str
    content: str


@dataclass(frozen=True, slots=True)
class Chunk:
    """A passage before retrieval. Source is relative to the knowledge directory."""

    document_id: str
    chunk_index: int
    source: str
    title: str
    category: str
    section: str
    content: str
    policy_version: str = "v1"
    parser: str = "markdown"

    @property
    def chunk_id(self) -> str:
        return f"{self.document_id}_{self.chunk_index:02d}"

    @property
    def parent_id(self) -> str:
        return self.document_id

    @property
    def section_text(self) -> str:
        """Keep the closest heading, excluding the synthetic preamble label."""
        if self.section == "body":
            return self.content
        return f"{self.section}\n{self.content}"

    @property
    def retrieval_text(self) -> str:
        """Include the policy title once without rewriting the citable passage."""
        if self.section == self.title and self.section != "body":
            return self.section_text
        return f"{self.title}\n{self.section_text}"


def _category(stem: str) -> str:
    for name, prefixes in _PREFIXES.items():
        if any(stem.startswith(p) or stem == p.rstrip("_") for p in prefixes):
            return name
    return "faq"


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


def _windows(body: str) -> Iterator[str]:
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    step = MAX_CHUNK_CHARS - OVERLAP_CHARS
    for start in range(0, len(body), step):
        yield body[start : start + MAX_CHUNK_CHARS]
        if start + MAX_CHUNK_CHARS >= len(body):
            break


def _normalize(text: str, *, join_lines: bool) -> str:
    text = unicodedata.normalize("NFKC", text.translate(_INVISIBLE))
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)
    if join_lines:
        text = re.sub(r"(?<=[\u4e00-\u9fff])\n(?=[\u4e00-\u9fff])", "", text)
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def parse_markdown(text: str, *, source: str) -> Document:
    """Parse the first H1 as the display title, keeping file identity separate."""
    path = PurePosixPath(source.replace("\\", "/"))
    stem = path.stem.lower()
    identity = path.as_posix().lower().encode("utf-8")
    digest = hashlib.sha1(identity, usedforsecurity=False).hexdigest()[:8]
    document_id = f"{stem.replace(' ', '_')}_{digest}"
    heading = _DOCUMENT_TITLE.search(text)
    title = _normalize(heading[1], join_lines=False) if heading else ""
    return Document(
        document_id=document_id,
        source=path.as_posix(),
        title=title or path.stem,
        category=_category(stem),
        content=text,
    )


def split_markdown(document: Document) -> list[Chunk]:
    chunks = []
    for heading, body in _sections(document.content):
        section = _normalize(heading, join_lines=False) or heading
        for piece in _windows(body):
            content = _normalize(piece, join_lines=True)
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
