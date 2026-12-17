"""Stable relative identities and intra-section windows, adapted from upstream."""

import hashlib
import re
from collections.abc import Iterator
from pathlib import PurePosixPath

from ..schemas.document import Document

MAX_CHUNK_CHARS = 500
OVERLAP_CHARS = 60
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


def _category(stem: str) -> str:
    for name, prefixes in _PREFIXES.items():
        if any(stem.startswith(p) or stem == p.rstrip("_") for p in prefixes):
            return name
    return "faq"


def windows(body: str) -> Iterator[str]:
    body = re.sub(r"\n{3,}", "\n\n", body).strip()
    step = MAX_CHUNK_CHARS - OVERLAP_CHARS
    for start in range(0, len(body), step):
        yield body[start : start + MAX_CHUNK_CHARS]
        if start + MAX_CHUNK_CHARS >= len(body):
            break


def make_document(source: str, title: str, text: str) -> Document:
    path = PurePosixPath(source.replace("\\", "/"))
    stem = path.stem.lower()
    identity = path.as_posix().lower().encode("utf-8")
    digest = hashlib.sha1(identity, usedforsecurity=False).hexdigest()[:8]
    document_id = f"{stem.replace(' ', '_')}_{digest}"
    return Document(
        document_id=document_id,
        source=path.as_posix(),
        title=title or path.stem,
        category=_category(stem),
        content=text,
    )
