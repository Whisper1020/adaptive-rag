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


def chunk_markdown(text: str, *, source: str) -> list[Chunk]:
    """Parse one document. Supply its knowledge-relative path, e.g. shipping.md."""
    path = PurePosixPath(source.replace("\\", "/"))
    stem = path.stem.lower()
    identity = path.as_posix().lower().encode("utf-8")
    digest = hashlib.sha1(identity, usedforsecurity=False).hexdigest()[:8]
    document_id = f"{stem.replace(' ', '_')}_{digest}"
    category = _category(stem)
    chunks = []
    for heading, body in _sections(text):
        section = _normalize(heading, join_lines=False) or heading
        for piece in _windows(body):
            content = _normalize(piece, join_lines=True)
            if content:
                chunks.append(
                    Chunk(
                        document_id=document_id,
                        chunk_index=len(chunks),
                        source=path.as_posix(),
                        title=path.stem,
                        category=category,
                        section=section,
                        content=content,
                    )
                )
    return chunks
