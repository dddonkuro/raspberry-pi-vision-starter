"""Document creation tools (DOC-004/005/006) through a real ToolRegistry/
ToolExecutor and a real ScopedFileSystem -- rendering itself is covered by
test_document_render.py.
"""
from __future__ import annotations

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.files.extract import extract_text
from vision_ai.files.scoped_fs import ScopedFileSystem
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.documents import CreatePdfTool, CreatePowerPointTool, CreateWordTool
from vision_ai.tools.registry import ToolRegistry


@pytest.fixture
def documents_env(tmp_path, audit_writer, pending_store):
    scoped_root = tmp_path / "scoped_root"
    scoped_root.mkdir()
    fs = ScopedFileSystem([str(scoped_root)])
    registry = ToolRegistry()
    registry.register(CreateWordTool(fs))
    registry.register(CreatePowerPointTool(fs))
    registry.register(CreatePdfTool(fs))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    return executor, scoped_root


@pytest.mark.asyncio
async def test_create_word_no_confirmation_needed(documents_env, interactive_principal) -> None:
    executor, scoped_root = documents_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="documents.create_word",
            args={"path": "report.docx", "title": "Report", "paragraphs": [{"text": "Body text."}]},
            principal=interactive_principal,
        )
    )
    assert result.success is True
    assert result.error_code is not ErrorCode.PENDING_CONFIRMATION
    assert (scoped_root / "report.docx").exists()
    assert "Body text." in extract_text(scoped_root / "report.docx")


@pytest.mark.asyncio
async def test_create_word_refuses_overwrite_by_default(documents_env, interactive_principal) -> None:
    executor, scoped_root = documents_env
    args = {"path": "report.docx", "title": "Report", "paragraphs": []}
    await executor.invoke(ToolCallRequest(tool_name="documents.create_word", args=args, principal=interactive_principal))

    second = await executor.invoke(
        ToolCallRequest(tool_name="documents.create_word", args=args, principal=interactive_principal)
    )
    assert second.success is False
    assert second.error_code is ErrorCode.CONFLICT


@pytest.mark.asyncio
async def test_create_word_overwrite_true_replaces(documents_env, interactive_principal) -> None:
    executor, scoped_root = documents_env
    await executor.invoke(ToolCallRequest(
        tool_name="documents.create_word",
        args={"path": "report.docx", "title": "Old", "paragraphs": [{"text": "old content"}]},
        principal=interactive_principal,
    ))
    result = await executor.invoke(ToolCallRequest(
        tool_name="documents.create_word",
        args={"path": "report.docx", "title": "New", "paragraphs": [{"text": "new content"}], "overwrite": True},
        principal=interactive_principal,
    ))
    assert result.success is True
    text = extract_text(scoped_root / "report.docx")
    assert "new content" in text
    assert "old content" not in text


@pytest.mark.asyncio
async def test_create_word_path_traversal_denied(documents_env, interactive_principal) -> None:
    executor, _ = documents_env
    result = await executor.invoke(ToolCallRequest(
        tool_name="documents.create_word",
        args={"path": "../escape.docx", "title": "X", "paragraphs": []},
        principal=interactive_principal,
    ))
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED


@pytest.mark.asyncio
async def test_create_powerpoint(documents_env, interactive_principal) -> None:
    executor, scoped_root = documents_env
    result = await executor.invoke(ToolCallRequest(
        tool_name="documents.create_powerpoint",
        args={
            "path": "deck.pptx", "title": "My Deck",
            "slides": [{"title": "Slide 1", "bullets": ["Point A"]}],
        },
        principal=interactive_principal,
    ))
    assert result.success is True
    text = extract_text(scoped_root / "deck.pptx")
    assert "My Deck" in text
    assert "Point A" in text


@pytest.mark.asyncio
async def test_create_pdf(documents_env, interactive_principal) -> None:
    executor, scoped_root = documents_env
    result = await executor.invoke(ToolCallRequest(
        tool_name="documents.create_pdf",
        args={"path": "out.pdf", "title": "PDF Title", "paragraphs": [{"text": "PDF body."}]},
        principal=interactive_principal,
    ))
    assert result.success is True
    text = extract_text(scoped_root / "out.pdf")
    assert "PDF Title" in text
    assert "PDF body." in text


@pytest.mark.asyncio
async def test_create_document_requires_documents_write_scope(documents_env) -> None:
    from vision_ai.security.authorization import Origin, Principal

    executor, _ = documents_env
    no_scope = Principal(user_id="u", scopes=frozenset(), origin=Origin.USER_INTERACTIVE)
    result = await executor.invoke(ToolCallRequest(
        tool_name="documents.create_word",
        args={"path": "x.docx", "title": "X", "paragraphs": []},
        principal=no_scope,
    ))
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED
