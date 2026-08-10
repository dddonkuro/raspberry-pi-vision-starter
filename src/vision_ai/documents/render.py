"""Deterministic renderers: structured spec in, a real DOCX/PPTX/PDF file
out. Each function is the only code that touches its respective library's
API -- tools never import ``docx``/``pptx``/``reportlab`` directly.
"""
from __future__ import annotations

from pathlib import Path
from xml.sax.saxutils import escape

from .specs import DocumentSpec, PdfSpec, PresentationSpec


def render_docx(spec: DocumentSpec, output_path: Path) -> None:
    import docx

    document = docx.Document()
    document.add_heading(spec.title, level=0)
    for para in spec.paragraphs:
        if para.heading_level:
            document.add_heading(para.text, level=para.heading_level)
            continue
        paragraph = document.add_paragraph()
        run = paragraph.add_run(para.text)
        run.bold = para.bold
        run.italic = para.italic
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(str(output_path))


def render_pptx(spec: PresentationSpec, output_path: Path) -> None:
    from pptx import Presentation

    prs = Presentation()
    title_slide = prs.slides.add_slide(prs.slide_layouts[0])
    title_slide.shapes.title.text = spec.title
    if len(title_slide.placeholders) > 1:
        title_slide.placeholders[1].text = ""

    bullet_layout = prs.slide_layouts[1]
    for slide_spec in spec.slides:
        slide = prs.slides.add_slide(bullet_layout)
        slide.shapes.title.text = slide_spec.title
        body = slide.placeholders[1].text_frame
        body.clear()
        for i, bullet in enumerate(slide_spec.bullets):
            target = body.paragraphs[0] if i == 0 else body.add_paragraph()
            target.text = bullet

    output_path.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(output_path))


def render_pdf(spec: PdfSpec, output_path: Path) -> None:
    from reportlab.lib.pagesizes import letter
    from reportlab.lib.styles import getSampleStyleSheet
    from reportlab.platypus import Paragraph as PlatypusParagraph
    from reportlab.platypus import SimpleDocTemplate, Spacer

    styles = getSampleStyleSheet()
    story = [PlatypusParagraph(escape(spec.title), styles["Title"]), Spacer(1, 12)]

    for para in spec.paragraphs:
        # reportlab's Paragraph interprets a small HTML-like markup subset
        # in its text -- escape the model-supplied text FIRST so any '<',
        # '>', '&' it contains can't be read as markup, then wrap the
        # escaped text in bold/italic tags ourselves. The renderer decides
        # the markup; the spec only ever carries plain text + flags.
        text = escape(para.text)
        if para.bold:
            text = f"<b>{text}</b>"
        if para.italic:
            text = f"<i>{text}</i>"
        style_name = f"Heading{para.heading_level}" if para.heading_level else "Normal"
        story.append(PlatypusParagraph(text, styles.get(style_name, styles["Normal"])))
        story.append(Spacer(1, 8))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    SimpleDocTemplate(str(output_path), pagesize=letter).build(story)
