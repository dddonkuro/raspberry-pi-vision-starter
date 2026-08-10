"""Deterministic renderers (DOC-004/005/006) -- render a spec, then read it
back via files/extract.py (our own extraction, exercised end to end) to
confirm the content round-trips.
"""
from __future__ import annotations

from vision_ai.documents.render import render_docx, render_pdf, render_pptx
from vision_ai.documents.specs import DocumentSpec, ParagraphSpec, PdfSpec, PresentationSpec, SlideSpec
from vision_ai.files.extract import extract_text


def test_render_docx_round_trip(tmp_path) -> None:
    spec = DocumentSpec(
        title="Report",
        paragraphs=[
            ParagraphSpec(text="Section One", heading_level=1),
            ParagraphSpec(text="Some body text.", bold=True),
        ],
    )
    path = tmp_path / "out.docx"
    render_docx(spec, path)

    assert path.exists()
    text = extract_text(path)
    assert "Section One" in text
    assert "Some body text." in text


def test_render_docx_creates_parent_dirs(tmp_path) -> None:
    spec = DocumentSpec(title="X", paragraphs=[])
    path = tmp_path / "nested" / "dir" / "out.docx"
    render_docx(spec, path)
    assert path.exists()


def test_render_pptx_round_trip(tmp_path) -> None:
    spec = PresentationSpec(
        title="My Deck",
        slides=[
            SlideSpec(title="Intro", bullets=["Point one", "Point two"]),
            SlideSpec(title="Conclusion", bullets=["Thanks"]),
        ],
    )
    path = tmp_path / "out.pptx"
    render_pptx(spec, path)

    assert path.exists()
    text = extract_text(path)
    assert "My Deck" in text
    assert "Intro" in text
    assert "Point one" in text
    assert "Conclusion" in text


def test_render_pptx_empty_slides_list(tmp_path) -> None:
    spec = PresentationSpec(title="Just a title", slides=[])
    path = tmp_path / "out.pptx"
    render_pptx(spec, path)
    assert path.exists()
    assert "Just a title" in extract_text(path)


def test_render_pdf_round_trip(tmp_path) -> None:
    spec = PdfSpec(
        title="My Report",
        paragraphs=[
            ParagraphSpec(text="Heading text", heading_level=1),
            ParagraphSpec(text="Plain paragraph."),
        ],
    )
    path = tmp_path / "out.pdf"
    render_pdf(spec, path)

    assert path.exists()
    text = extract_text(path)
    assert "My Report" in text
    assert "Heading text" in text
    assert "Plain paragraph." in text


def test_render_pdf_escapes_special_characters(tmp_path) -> None:
    """Model-supplied text containing '<', '>', '&' must not be
    interpreted as reportlab markup (or break rendering entirely)."""
    spec = PdfSpec(
        title="Title",
        paragraphs=[ParagraphSpec(text="Use <script>alert('x')</script> & <b>fake bold</b>", bold=True)],
    )
    path = tmp_path / "out.pdf"
    render_pdf(spec, path)  # must not raise

    text = extract_text(path)
    assert "script" in text  # the literal text survived, not stripped as a tag
    assert "fake bold" in text


def test_render_pdf_bold_and_italic_flags(tmp_path) -> None:
    spec = PdfSpec(
        title="T",
        paragraphs=[
            ParagraphSpec(text="Bold text", bold=True),
            ParagraphSpec(text="Italic text", italic=True),
        ],
    )
    path = tmp_path / "out.pdf"
    render_pdf(spec, path)  # must not raise with either flag combination
    text = extract_text(path)
    assert "Bold text" in text
    assert "Italic text" in text
