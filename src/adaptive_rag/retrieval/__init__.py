"""Public entry points for preparing the knowledge base."""

from .chunking import Chunk, chunk_markdown
from .ingest import load_knowledge

__all__ = ["Chunk", "chunk_markdown", "load_knowledge"]
