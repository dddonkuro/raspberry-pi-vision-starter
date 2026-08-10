"""Document creation tools (DOC-004, DOC-005, DOC-006).

LOW risk, no SEC-005 confirmation -- creating a file inside an
already-approved folder has no external visibility, the same reasoning
that makes ``reminder.create``/``email.draft`` LOW/no-confirm (Phases 2/4).
What these tools DO guard against is silently clobbering an existing file:
each requires an explicit ``overwrite=True`` to replace something already
there, returning ``ErrorCode.CONFLICT`` otherwise -- a lightweight,
non-SEC-005 safety check (there's no one to "confirm" with here beyond the
caller re-issuing the same call with the flag set).
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import Field

from ..documents.render import render_docx, render_pdf, render_pptx
from ..documents.specs import DocumentSpec, ParagraphSpec, PdfSpec, PresentationSpec, SlideSpec
from ..files.scoped_fs import PathTraversalError
from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult

if TYPE_CHECKING:
    from ..files.scoped_fs import ScopedFileSystem


def _check_overwrite(fs: "ScopedFileSystem", path: str, overwrite: bool) -> ToolResult | None:
    if not overwrite and fs.exists(path):
        return ToolResult(
            success=False,
            message=f'"{path}" already exists. Pass overwrite=true to replace it.',
            error_code=ErrorCode.CONFLICT,
        )
    return None


class CreateWordArgs(ToolArgs):
    path: str
    title: str
    paragraphs: list[ParagraphSpec] = Field(default_factory=list)
    overwrite: bool = False


class CreateWordTool(AssistantTool):
    args_model = CreateWordArgs

    def __init__(self, fs: "ScopedFileSystem") -> None:
        self._fs = fs
        self.metadata = ToolMetadata(
            name="documents.create_word",
            description=(
                "Create a formatted Word (.docx) document from a title and a list of "
                "paragraphs (each optionally bold/italic/a heading level 1-3)."
            ),
            category="documents",
            read_only=False,
            requires_confirmation=False,
            permissions=("documents.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=20.0,
        )

    async def execute(
        self, path: str, title: str, paragraphs: list[ParagraphSpec] | None = None, overwrite: bool = False
    ) -> ToolResult:
        conflict = _check_overwrite(self._fs, path, overwrite)
        if conflict is not None:
            return conflict
        try:
            resolved = self._fs.resolve(path, for_write=True)
        except PathTraversalError:
            return ToolResult(
                success=False, message="That path isn't inside an approved folder.",
                error_code=ErrorCode.PERMISSION_DENIED,
            )
        render_docx(DocumentSpec(title=title, paragraphs=paragraphs or []), resolved)
        return ToolResult(success=True, data={"path": path}, message=f'Created "{path}".')


class CreatePowerPointArgs(ToolArgs):
    path: str
    title: str
    slides: list[SlideSpec] = Field(default_factory=list)
    overwrite: bool = False


class CreatePowerPointTool(AssistantTool):
    args_model = CreatePowerPointArgs

    def __init__(self, fs: "ScopedFileSystem") -> None:
        self._fs = fs
        self.metadata = ToolMetadata(
            name="documents.create_powerpoint",
            description=(
                "Create a PowerPoint (.pptx) presentation from a title slide and a list "
                "of content slides, each with a title and bullet points."
            ),
            category="documents",
            read_only=False,
            requires_confirmation=False,
            permissions=("documents.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=20.0,
        )

    async def execute(
        self, path: str, title: str, slides: list[SlideSpec] | None = None, overwrite: bool = False
    ) -> ToolResult:
        conflict = _check_overwrite(self._fs, path, overwrite)
        if conflict is not None:
            return conflict
        try:
            resolved = self._fs.resolve(path, for_write=True)
        except PathTraversalError:
            return ToolResult(
                success=False, message="That path isn't inside an approved folder.",
                error_code=ErrorCode.PERMISSION_DENIED,
            )
        render_pptx(PresentationSpec(title=title, slides=slides or []), resolved)
        return ToolResult(success=True, data={"path": path}, message=f'Created "{path}".')


class CreatePdfArgs(ToolArgs):
    path: str
    title: str
    paragraphs: list[ParagraphSpec] = Field(default_factory=list)
    overwrite: bool = False


class CreatePdfTool(AssistantTool):
    args_model = CreatePdfArgs

    def __init__(self, fs: "ScopedFileSystem") -> None:
        self._fs = fs
        self.metadata = ToolMetadata(
            name="documents.create_pdf",
            description="Create a PDF document from a title and a list of paragraphs.",
            category="documents",
            read_only=False,
            requires_confirmation=False,
            permissions=("documents.write",),
            risk_level=RiskLevel.LOW,
            timeout_s=20.0,
        )

    async def execute(
        self, path: str, title: str, paragraphs: list[ParagraphSpec] | None = None, overwrite: bool = False
    ) -> ToolResult:
        conflict = _check_overwrite(self._fs, path, overwrite)
        if conflict is not None:
            return conflict
        try:
            resolved = self._fs.resolve(path, for_write=True)
        except PathTraversalError:
            return ToolResult(
                success=False, message="That path isn't inside an approved folder.",
                error_code=ErrorCode.PERMISSION_DENIED,
            )
        render_pdf(PdfSpec(title=title, paragraphs=paragraphs or []), resolved)
        return ToolResult(success=True, data={"path": path}, message=f'Created "{path}".')
