"""Local layout parsing. Heavy optional dependencies are loaded on first use."""

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from ...schemas.document import Chunk, Document
from ..chunking import make_document, windows
from ..cleaning import normalize
from .base import ParseError

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class Element:
    kind: str
    text: str
    page: int | None = None
    html: str | None = None


def _clean(text: str) -> str:
    # Conservative cleanup of OCR spacing. Keep Latin codes and numbers intact.
    text = normalize(text, join_lines=False)
    text = re.sub(r"(?<=[\u4e00-\u9fff]) +(?=[\u4e00-\u9fff])", "", text)
    return _mask(text)


def _mask(text: str) -> str:
    # Basic example masks only. Do not assume that OCR output is anonymous.
    return re.sub(
        r"(?<!\d)(?:1[3-9]\d{9}|\d{17}[\dXx]|\d{16,19})(?!\d)", "[已隐藏]", text
    )


def _all_pages_have_text(path: Path) -> bool:
    from pypdf import PdfReader

    # A selectable cover must not hide subsequent scanned pages.
    pages = PdfReader(path).pages
    return bool(pages) and all((page.extract_text() or "").strip() for page in pages)


def _table_text(html: str) -> str:
    """Preserve cell boundaries in the evidence, including empty cells."""
    from bs4 import BeautifulSoup

    rows = BeautifulSoup(html, "html.parser").find_all("tr")
    return "\n".join(
        " | ".join(
            _clean(cell.get_text(" ", strip=True))
            for cell in row.find_all(["td", "th"])
        )
        for row in rows
    ).strip()


def _partition(path: Path, strategy: str) -> list[Element]:
    from unstructured.partition.auto import partition

    options = (
        {}
        if strategy == "docx"
        else {"strategy": strategy, "languages": ["chi_sim", "eng"]}
    )
    result = []
    for raw in partition(filename=str(path), **options):
        if raw.category in {"Header", "Footer", "PageBreak"}:
            continue
        html = getattr(raw.metadata, "text_as_html", None)
        if raw.category == "Table":
            # Without HTML there is no reliable way to reconstruct column order.
            text = _table_text(html) if html else ""
            if not text:
                text = _mask(normalize(raw.text or "", join_lines=False))
        else:
            text = _clean(raw.text or "")
        if text:
            result.append(
                Element(
                    raw.category,
                    text,
                    raw.metadata.page_number,
                    _mask(html) if html else None,
                )
            )
    return result


def _suspicious(elements: list[Element]) -> bool:
    """Heuristic for fast PDF extraction, tuned to catch title-only runs."""
    length = sum(len(e.text) for e in elements)
    headings = sum(len(e.text) for e in elements if e.kind == "Title")
    return (
        not length
        or headings * 2 >= length
        or any(
            a.kind == b.kind == "Title" and a.text.endswith(("。", "！", "？"))
            for a, b in zip(elements, elements[1:])
        )
    )


def _blocks(elements: list[Element]):
    """Never combine pages or join a table with the paragraph above it."""
    section = "body"
    page = None
    lines = []
    for e in elements:
        separate = e.kind in {"Title", "Table", "Image", "Figure"}
        if lines and (separate or e.page != page):
            yield section, page, "text", "\n".join(lines), None
            lines.clear()
        page = e.page
        if e.kind == "Title":
            section = e.text
        elif separate:
            yield section, page, e.kind, e.text, e.html
        else:
            lines.append(e.text)
    if lines:
        yield section, page, "text", "\n".join(lines), None


class UnstructuredParser:
    def parse(self, path: Path) -> tuple[Document, list[Chunk]]:
        suffix = path.suffix.lower()
        strategy = "docx" if suffix == ".docx" else "hi_res"
        try:
            if suffix == ".pdf":
                try:
                    if _all_pages_have_text(path):
                        strategy = "fast"
                except Exception:
                    log.warning("%s 无法检查文本层，尝试版面解析", path.name)
            if strategy == "fast":
                try:
                    elements = _partition(path, strategy)
                except Exception:
                    elements = []
                if _suspicious(elements):
                    log.warning("%s 文本提取异常，重试 hi_res", path.name)
                    strategy = "hi_res"
            if strategy != "fast":
                elements = _partition(path, strategy)
        except ImportError as exc:
            raise ParseError(
                f"{path.name} 缺少多格式解析依赖，请安装 .[docs] ({exc.name})"
            ) from exc
        except Exception as exc:
            raise ParseError(
                f"{path.name} 的 {strategy} 解析失败 ({type(exc).__name__})，请检查文件、模型和 OCR 环境"
            ) from exc

        title = next((e.text for e in elements if e.kind == "Title"), path.stem)
        doc = make_document(path.name, title, "\n\n".join(e.text for e in elements))
        chunks = []
        for section, page, kind, body, html in _blocks(elements):
            pieces = [body] if kind == "Table" else windows(body)
            for piece in pieces:
                chunks.append(
                    Chunk(
                        document_id=doc.document_id,
                        source=doc.source,
                        title=doc.title,
                        category=doc.category,
                        section=section,
                        content=piece,
                        parser=f"unstructured/{strategy}",
                        chunk_index=len(chunks),
                        page=page,
                        element_type=kind,
                        table_html=html,
                    )
                )
        if not chunks:
            raise ParseError(f"{path.name} 无可检索正文，请检查版面或 OCR 语言包")
        return doc, chunks
