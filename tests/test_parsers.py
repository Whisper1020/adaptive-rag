from types import SimpleNamespace

import pytest

from adaptive_rag.ingestion.parsers import parser_for
from adaptive_rag.ingestion.parsers import unstructured as parser
from adaptive_rag.ingestion.parsers.base import ParseError
from adaptive_rag.ingestion.parsers.unstructured import Element
from adaptive_rag.retrieval import load_corpus


@pytest.mark.parametrize("suffix", [".PNG", ".jpg", ".TIFF", ".webp", ".pdf", ".docx"])
def test_dispatch(suffix):
    assert isinstance(parser_for(suffix), parser.UnstructuredParser)
    assert parser_for(".xls") is None


@pytest.mark.parametrize("selectable", [True, False])
def test_realistic_pdf_route_keeps_fee_and_table(monkeypatch, tmp_path, selectable):
    (tmp_path / "shipping.pdf").touch()
    monkeypatch.setattr(parser, "_all_pages_have_text", lambda p: selectable)
    calls = []

    def partition(path, strategy):
        calls.append(strategy)
        if strategy == "fast":
            return [
                Element("Title", "包邮门槛"),
                Element("Title", "新疆需付8元。"),
                Element("Title", "表格"),
            ]
        return [
            Element("Title", "配送说明", 1),
            Element("Title", "运费", 1),
            Element("NarrativeText", "新疆需付8元。", 1),
            Element("NarrativeText", "另见下表", 2),
            Element("Table", "新疆 8", 2, "<table>新疆 8</table>"),
            Element("Image", "附注", 2),
        ]

    monkeypatch.setattr(parser, "_partition", partition)
    db = load_corpus(tmp_path)
    assert calls == (["fast", "hi_res"] if selectable else ["hi_res"])
    fee, ref, table, note = db.chunks.values()
    assert fee.parser == "unstructured/hi_res" and fee.content == "新疆需付8元。"
    assert fee.page == 1 and ref.page == 2
    assert table.table_html == "<table>新疆 8</table>" and table.section == "运费"
    assert note.element_type == "Image"


def test_fast_pdf_retained_when_usable(tmp_path, monkeypatch):
    monkeypatch.setattr(parser, "_all_pages_have_text", lambda p: True)
    monkeypatch.setattr(
        parser,
        "_partition",
        lambda p, s: [
            Element("Title", "政策"),
            Element("NarrativeText", "实际支付满59元。"),
        ],
    )
    _, chunks = parser_for(".pdf").parse(tmp_path / "shipping.pdf")
    assert chunks[0].parser == "unstructured/fast"


def test_optional_missing_dependency_and_empty_ocr(tmp_path, monkeypatch):
    (tmp_path / "scan.png").touch()

    def missing(*args):
        raise ModuleNotFoundError(name="unstructured")

    monkeypatch.setattr(parser, "_partition", missing)
    with pytest.raises(ParseError, match=r"scan.png.*docs"):
        load_corpus(tmp_path)
    monkeypatch.setattr(parser, "_partition", lambda *a: [])
    with pytest.raises(ParseError, match="无可检索正文"):
        load_corpus(tmp_path)


def test_cleanup_in_parent_and_child(monkeypatch, tmp_path):
    import sys

    def raw(**kwargs):
        assert set(kwargs) == {"filename"}
        meta = SimpleNamespace(page_number=None, text_as_html=None)
        return [
            SimpleNamespace(category=k, text=v, metadata=meta)
            for k, v in [
                ("Header", "页眉"),
                ("Title", "示 例"),
                ("NarrativeText", "新 疆 8 元，电话 13812345678"),
                ("Footer", "页脚"),
            ]
        ]

    monkeypatch.setitem(
        sys.modules, "unstructured.partition.auto", SimpleNamespace(partition=raw)
    )
    doc, chunks = parser_for(".docx").parse(tmp_path / "sample.docx")
    assert doc.title == "示例"
    assert "页眉" not in doc.content and "页脚" not in doc.content
    assert "新疆" in chunks[0].content
    assert "13812345678" not in doc.content + chunks[0].content
    assert chunks[0].page is None


def test_mixed_pdf_uses_layout(monkeypatch, tmp_path):
    import sys

    pages = [
        SimpleNamespace(extract_text=lambda: "封面"),
        SimpleNamespace(extract_text=lambda: ""),
    ]
    monkeypatch.setitem(
        sys.modules,
        "pypdf",
        SimpleNamespace(PdfReader=lambda path: SimpleNamespace(pages=pages)),
    )
    monkeypatch.setattr(
        parser,
        "_partition",
        lambda path, strategy: [Element("NarrativeText", "扫描页", 2)],
    )
    _, chunks = parser_for(".pdf").parse(tmp_path / "mixed.pdf")
    assert chunks[0].parser == "unstructured/hi_res"


def test_document_table_cell_order_and_masking(monkeypatch, tmp_path):
    import sys

    pytest.importorskip("bs4")
    html = "<table><tr><th>地区</th><th>费用</th></tr><tr><td>新疆</td><td>8 元</td></tr><tr><td></td><td>13812345678</td></tr></table>"
    table = SimpleNamespace(
        category="Table",
        text="",
        metadata=SimpleNamespace(page_number=1, text_as_html=html),
    )
    monkeypatch.setitem(
        sys.modules,
        "unstructured.partition.auto",
        SimpleNamespace(partition=lambda **kwargs: [table]),
    )
    doc, chunks = parser_for(".docx").parse(tmp_path / "fees.docx")
    assert chunks[0].content == "地区 | 费用\n新疆 | 8 元\n | [已隐藏]"
    assert "13812345678" not in doc.content + chunks[0].table_html
