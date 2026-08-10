"""Format-aware text extraction (DOC-001) -- round-trip: build a real file
with the same library that would produce one in practice, then extract it
back and check the content survives.
"""
from __future__ import annotations

import pytest

from vision_ai.files.extract import UnsupportedFileTypeError, extract_text


def test_plain_txt(tmp_path) -> None:
    path = tmp_path / "note.txt"
    path.write_text("Hello, world.")
    assert extract_text(path) == "Hello, world."


def test_markdown(tmp_path) -> None:
    path = tmp_path / "note.md"
    path.write_text("# Title\n\nSome *text*.")
    assert "# Title" in extract_text(path)


def test_csv(tmp_path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("name,age\nAlice,30\nBob,25\n")
    text = extract_text(path)
    assert "name | age" in text
    assert "Alice | 30" in text


def test_xlsx(tmp_path) -> None:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sheet1"
    ws.append(["name", "age"])
    ws.append(["Alice", 30])
    path = tmp_path / "data.xlsx"
    wb.save(str(path))

    text = extract_text(path)
    assert "Sheet: Sheet1" in text
    assert "name | age" in text
    assert "Alice | 30" in text


def test_docx(tmp_path) -> None:
    import docx

    document = docx.Document()
    document.add_paragraph("First paragraph.")
    document.add_paragraph("Second paragraph.")
    path = tmp_path / "doc.docx"
    document.save(str(path))

    text = extract_text(path)
    assert "First paragraph." in text
    assert "Second paragraph." in text


def test_docx_table(tmp_path) -> None:
    import docx

    document = docx.Document()
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Name"
    table.rows[0].cells[1].text = "Score"
    path = tmp_path / "doc.docx"
    document.save(str(path))

    text = extract_text(path)
    assert "Name | Score" in text


def test_pptx(tmp_path) -> None:
    from pptx import Presentation

    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "My Slide"
    path = tmp_path / "deck.pptx"
    prs.save(str(path))

    text = extract_text(path)
    assert "Slide 1" in text
    assert "My Slide" in text


def test_pdf(tmp_path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.platypus import Paragraph, SimpleDocTemplate
    from reportlab.lib.styles import getSampleStyleSheet

    path = tmp_path / "doc.pdf"
    styles = getSampleStyleSheet()
    SimpleDocTemplate(str(path), pagesize=letter).build(
        [Paragraph("Hello from PDF.", styles["Normal"])]
    )

    text = extract_text(path)
    assert "Hello from PDF." in text
    assert "Page 1" in text


def test_unsupported_extension_raises(tmp_path) -> None:
    path = tmp_path / "video.mp4"
    path.write_bytes(b"not a real video")
    with pytest.raises(UnsupportedFileTypeError):
        extract_text(path)
