"""Read the top-level Markdown policies in deterministic order."""

from pathlib import Path

from .chunking import Chunk, chunk_markdown


def load_knowledge(directory: Path) -> list[Chunk]:
    """Keep the first occurrence of each normalized passage across the corpus."""
    chunks = []
    seen: set[str] = set()
    for path in sorted(directory.iterdir()):
        if (
            path.name.startswith(".")
            or path.suffix.lower() != ".md"
            or not path.is_file()
        ):
            continue
        text = path.read_text(encoding="utf-8-sig")
        for chunk in chunk_markdown(text, source=path.name):
            if chunk.content in seen:
                continue
            seen.add(chunk.content)
            chunks.append(chunk)
    return chunks
