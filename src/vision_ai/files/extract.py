"""Format-aware text extraction (DOC-001): TXT, Markdown, PDF, DOCX, PPTX,
CSV, XLSX. One function, dispatching on file extension -- callers (just
``tools/files.py``) never need to know which library backs which format.

Read-only and format-specific by construction: nothing here executes
macros, follows PDF/DOCX embedded links, or evaluates spreadsheet formulas
(openpyxl is used in ``data_only`` mode where relevant) -- extraction is
text-in, text-out.
"""
from __future__ import annotations

import csv
from pathlib import Path

SUPPORTED_EXTENSIONS = frozenset({".txt", ".md", ".markdown", ".pdf", ".docx", ".pptx", ".csv", ".xlsx"})


class UnsupportedFileTypeError(Exception):
    pass


def extract_text(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in (".txt", ".md", ".markdown"):
        return _read_plain(path)
    if suffix == ".pdf":
        return _read_pdf(path)
    if suffix == ".docx":
        return _read_docx(path)
    if suffix == ".pptx":
        return _read_pptx(path)
    if suffix == ".csv":
        return _read_csv(path)
    if suffix == ".xlsx":
        return _read_xlsx(path)
    raise UnsupportedFileTypeError(
        f"'{suffix}' is not a supported file type "
        f"(supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))})."
    )


def _read_plain(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _read_pdf(path: Path) -> str:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = []
    for i, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        pages.append(f"--- Page {i} ---\n{text.strip()}")
    return "\n\n".join(pages)


def _read_docx(path: Path) -> str:
    import docx

    document = docx.Document(str(path))
    parts = [p.text for p in document.paragraphs if p.text.strip()]
    for table in document.tables:
        for row in table.rows:
            parts.append(" | ".join(cell.text.strip() for cell in row.cells))
    return "\n".join(parts)


def _read_pptx(path: Path) -> str:
    from pptx import Presentation

    prs = Presentation(str(path))
    slides_text = []
    for i, slide in enumerate(prs.slides, start=1):
        lines = [f"--- Slide {i} ---"]
        for shape in slide.shapes:
            if shape.has_text_frame:
                for paragraph in shape.text_frame.paragraphs:
                    text = "".join(run.text for run in paragraph.runs)
                    if text.strip():
                        lines.append(text)
        slides_text.append("\n".join(lines))
    return "\n\n".join(slides_text)


def _read_csv(path: Path) -> str:
    with path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
        reader = csv.reader(handle)
        rows = [" | ".join(cell.strip() for cell in row) for row in reader]
    return "\n".join(rows)


def _read_xlsx(path: Path) -> str:
    import openpyxl

    workbook = openpyxl.load_workbook(str(path), read_only=True, data_only=True)
    sheets_text = []
    for sheet in workbook.worksheets:
        lines = [f"--- Sheet: {sheet.title} ---"]
        for row in sheet.iter_rows(values_only=True):
            if any(cell is not None for cell in row):
                lines.append(" | ".join("" if cell is None else str(cell) for cell in row))
        sheets_text.append("\n".join(lines))
    return "\n\n".join(sheets_text)
