"""Inspect local document parsing without building an index or calling an LLM."""

import argparse
import json
from pathlib import Path

from adaptive_rag.ingestion.parsers import parser_for


def inspect(path: Path):
    parser = parser_for(path.suffix)
    if not parser:
        raise ValueError(f"不支持 {path.suffix}")
    doc, chunks = parser.parse(path)
    return dict(
        source=doc.source,
        parser=chunks[0].parser if chunks else None,
        chunks=[
            dict(
                id=c.chunk_id,
                page=c.page,
                section=c.section,
                kind=c.element_type,
                html=bool(c.table_html),
                text=c.content,
            )
            for c in chunks
        ],
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    for path in args.files:
        print(json.dumps(inspect(path), ensure_ascii=False), flush=True)
