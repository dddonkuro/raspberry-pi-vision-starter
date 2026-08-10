"""Structured specs for document creation (DOC-004/005/006).

These are the only interface the model has to document creation -- it
fills in plain text and a few structural hints (bold/italic/heading
level), and ``render.py`` decides how that becomes actual DOCX/PPTX/PDF
markup. There is no field here that lets a spec carry raw XML, HTML, or
markup of any kind (SRS §6.5: "The LLM shall not manipulate low-level
Office document internals directly").
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class ParagraphSpec(BaseModel):
    text: str
    bold: bool = False
    italic: bool = False
    heading_level: int | None = Field(default=None, ge=1, le=3)


class DocumentSpec(BaseModel):
    title: str
    paragraphs: list[ParagraphSpec] = Field(default_factory=list)


class SlideSpec(BaseModel):
    title: str
    bullets: list[str] = Field(default_factory=list)


class PresentationSpec(BaseModel):
    title: str
    slides: list[SlideSpec] = Field(default_factory=list)


class PdfSpec(BaseModel):
    title: str
    paragraphs: list[ParagraphSpec] = Field(default_factory=list)
