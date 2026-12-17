from .base import DocumentParser
from .markdown import MarkdownParser
from .unstructured import UnstructuredParser


def parser_for(suffix: str) -> DocumentParser | None:
    suffix = suffix.lower()
    if suffix == ".md":
        return MarkdownParser()
    if suffix in {".pdf", ".docx", ".png", ".jpeg", ".jpg", ".webp", ".tiff", ".tif"}:
        return UnstructuredParser()
    return None
