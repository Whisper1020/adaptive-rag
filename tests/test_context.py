from pathlib import Path

import pytest

from adaptive_rag.retrieval import chunk_markdown, load_corpus, load_knowledge

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


def test_retrieval_text_is_separate_from_evidence():
    corpus = load_corpus(KNOWLEDGE)
    coupon = corpus.chunks["coupons_2d68704d_00"]
    assert "NEW10" not in coupon.content
    assert coupon.section_text == f"新客券 NEW10\n{coupon.content}"
    assert coupon.retrieval_text == f"优惠券规则\n新客券 NEW10\n{coupon.content}"
    assert coupon.source == "coupons.md"
    assert list(corpus.chunks.values()) == load_knowledge(KNOWLEDGE)


def test_repeated_headings_and_untitled_text():
    intro, child = chunk_markdown("# 指南\n导言\n## 指南\n规则", source="guide.md")
    assert intro.retrieval_text == "指南\n导言"
    assert child.retrieval_text == "指南\n规则"
    plain = chunk_markdown("正文", source="guide.md")[0]
    assert plain.section_text == plain.content
    assert plain.retrieval_text == "guide\n正文"
    assert chunk_markdown("## 小节\n政策", source="a.md")[0].title == "a"


def test_expand_preserves_hit_order_and_original_parent_text():
    corpus = load_corpus(KNOWLEDGE)
    fee, region = "shipping_6c5f3232_01", "shipping_6c5f3232_00"
    coupon = "coupons_2d68704d_01"
    assert "新疆" not in corpus.chunks[fee].content
    delivery, discount = corpus.expand_parents([fee, coupon, fee])
    assert delivery.document.content == (KNOWLEDGE / "shipping.md").read_text(
        encoding="utf-8"
    )
    assert "新疆" in delivery.document.content
    assert delivery.matched_chunk_ids == (fee,)
    assert discount.matched_chunk_ids == (coupon,)
    assert delivery.document.document_id == corpus.chunks[fee].parent_id
    assert corpus.expand_parents([fee, region])[0].matched_chunk_ids == (fee, region)
    assert corpus.expand_parents([]) == []
    with pytest.raises(KeyError):
        corpus.expand_parents(["missing"])


def test_parent_is_not_rebuilt_from_overlapping_or_deduplicated_children(tmp_path):
    (tmp_path / "a.md").write_text("重复", encoding="utf-8")
    body = "# 文档\n重复\n## 条款\n" + "长" * 501
    (tmp_path / "b.md").write_text(body, encoding="utf-8")
    corpus = load_corpus(tmp_path)
    hits = [c.chunk_id for c in corpus.chunks.values() if c.source == "b.md"]
    assert len(hits) == 2
    (parent,) = corpus.expand_parents(hits)
    assert parent.document.content == body
