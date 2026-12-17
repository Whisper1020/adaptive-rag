"""Run from the checkout with python examples/inspect_chunks.py."""

from pathlib import Path

from adaptive_rag.retrieval import load_knowledge

if __name__ == "__main__":
    knowledge = Path(__file__).resolve().parents[1] / "knowledge"
    chunks = load_knowledge(knowledge)
    for chunk in chunks:
        print(f"[{chunk.chunk_id}] {chunk.source} / {chunk.section}")
        print(chunk.content, end="\n\n")
    print(f"去重后共 {len(chunks)} 个片段。")
