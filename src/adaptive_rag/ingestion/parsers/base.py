from pathlib import Path
from typing import Protocol

from ...schemas.document import Chunk, Document


class DocumentParser(Protocol):
    def parse(self, path: Path) -> tuple[Document, list[Chunk]]: ...


class ParseError(ValueError):
    """A recognized file could not be converted into usable evidence."""
