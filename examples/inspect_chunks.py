"""Run from the checkout with python examples/inspect_chunks.py."""

from pathlib import Path

from adaptive_rag.retrieval import load_corpus

if __name__ == "__main__":
    knowledge = Path(__file__).resolve().parents[1] / "knowledge"
    corpus = load_corpus(knowledge)
    for chunk in corpus.chunks.values():
        print(f"[{chunk.chunk_id}] {chunk.source} / {chunk.section}")
        print(chunk.content, end="\n\n")
    print(f"去重后共 {len(corpus.chunks)} 个片段。")

    coupon = corpus.chunks["coupons_2d68704d_00"]
    print("\n加上标题的检索文本")
    print(coupon.retrieval_text)

    # Simulate one hit so that the example does not need an embedding model.
    fee = corpus.chunks["shipping_6c5f3232_01"]
    (parent,) = corpus.expand_parents([fee.chunk_id])
    print("\n模拟命中的子块", parent.matched_chunk_ids)
    print(fee.content)
    print("\n可选的父文档上下文", parent.document.source)
    print(parent.document.content)
