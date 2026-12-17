"""Compatibility imports for the initial Markdown lesson."""

from ..ingestion.parsers.markdown import chunk_markdown, parse_markdown, split_markdown
from ..schemas.document import Chunk, Document

__all__ = ["Chunk", "Document", "chunk_markdown", "parse_markdown", "split_markdown"]
