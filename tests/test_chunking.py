from pathlib import Path

import pytest

from adaptive_rag.retrieval import chunk_markdown, load_knowledge

KNOWLEDGE = Path(__file__).resolve().parents[1] / "knowledge"


def test_shipping_sections_separate_region_from_fee():
    text = (KNOWLEDGE / "shipping.md").read_text(encoding="utf-8-sig")
    chunks = chunk_markdown(text, source="shipping.md")
    assert [c.section for c in chunks] == ["默认时效", "包邮门槛", "催发货", "物流异常"]
    timing, fee = chunks[:2]
    assert "新疆" in timing.content and "新疆" not in fee.content
    assert "8 元偏远附加费" in fee.content and "包邮门槛" not in fee.content
    assert fee.chunk_id == "shipping_6c5f3232_01"
    assert fee.document_id == timing.document_id == "shipping_6c5f3232"
    assert fee.title == "配送说明"
    assert fee.category == "shipping"
    assert fee.source == "shipping.md"


def test_sample_corpus_is_repeatable():
    chunks = load_knowledge(KNOWLEDGE)
    assert chunks == load_knowledge(KNOWLEDGE)
    by_id = {c.chunk_id: c for c in chunks}
    assert len(by_id) == len(chunks)
    assert by_id["coupons_2d68704d_01"].section == "包邮券 SHIP0"
    intro = by_id["shipping_remote_104aa5d1_00"]
    assert intro.section == "偏远与岛屿配送补充"
    assert intro.content.startswith("政策版本:2024-12-v3\n\n主政策:")
    assert intro.policy_version == "v1"


@pytest.mark.parametrize(
    "text", ["", "\n \n", "# 标题", "# 标题\n\n## 空节\n", "\u200b"]
)
def test_empty_sections_produce_no_chunks(text):
    assert chunk_markdown(text, source="faq.md") == []


def test_preamble_headings_and_normalization():
    text = "导言\n# 目录\n## 空节\n### Ａ\n配\u200b送\n说明  ５９元\n\n#### 附注"
    intro, policy = chunk_markdown(text, source="faq.md")
    assert (intro.section, intro.content) == ("body", "导言")
    assert (policy.section, policy.content) == ("A", "配送说明 59元\n\n#### 附注")
    assert policy.chunk_index == 1


@pytest.mark.parametrize("length", [500, 501, 940, 941])
def test_windows_overlap_only_inside_a_section(length):
    body = ("0123456789abcdef" * 60)[:length]
    chunks = chunk_markdown(f"## 一\n{body}\n## 二\n结束", source="faq.md")
    expected = [body[:500]]
    if length > 500:
        expected.append(body[440:940])
    if length > 940:
        expected.append(body[880:])
    assert [c.content for c in chunks] == [*expected, "结束"]
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_directory_order_bom_and_exact_deduplication(tmp_path):
    for name in ["copy-b", "copy-a"]:
        root = tmp_path / name
        root.mkdir()
        (root / "z.md").write_text("# Z\n59元\n## 新\n60元", encoding="utf-8")
        (root / "a.md").write_text("# A\n５９元", encoding="utf-8-sig")
        (root / ".draft.md").write_text("hidden", encoding="utf-8")
        (root / "note.txt").write_text("ignored", encoding="utf-8")
    chunks = load_knowledge(tmp_path / "copy-a")
    assert chunks == load_knowledge(tmp_path / "copy-b")
    assert [(c.source, c.section, c.chunk_index, c.content) for c in chunks] == [
        ("a.md", "A", 0, "59元"),
        ("z.md", "新", 1, "60元"),
    ]


def test_prefix_order_and_source_identity():
    installment = chunk_markdown("A", source="installment_huabei.md")[0]
    appliance = chunk_markdown("B", source="install_appliance.md")[0]
    assert (installment.category, appliance.category) == ("payment", "product")
    left = chunk_markdown("same", source="a/faq.md")[0]
    right = chunk_markdown("same", source="b/faq.md")[0]
    assert left.document_id != right.document_id
