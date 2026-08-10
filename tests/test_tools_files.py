"""File tools (FILE-001/002, DOC-001) through a real ToolRegistry/
ToolExecutor and a real ScopedFileSystem (tmp_path) -- the extraction
boundary itself is covered by test_extract.py.
"""
from __future__ import annotations

import pytest

from vision_ai.agent.executor import ToolCallRequest, ToolExecutor
from vision_ai.files.scoped_fs import ScopedFileSystem
from vision_ai.security.authorization import PolicySettings
from vision_ai.tools.base import ErrorCode
from vision_ai.tools.files import ListFilesTool, ReadFileTool
from vision_ai.tools.registry import ToolRegistry


@pytest.fixture
def files_env(tmp_path, audit_writer, pending_store):
    # A dedicated subdirectory, distinct from where audit_writer/
    # pending_store write their own SQLite files (both default to
    # tmp_path/"assistant") -- otherwise that directory would itself show
    # up inside files.list's results.
    scoped_root = tmp_path / "scoped_root"
    scoped_root.mkdir()
    fs = ScopedFileSystem([str(scoped_root)])
    registry = ToolRegistry()
    registry.register(ListFilesTool(fs))
    registry.register(ReadFileTool(fs))
    executor = ToolExecutor(registry, audit_writer, pending_store, PolicySettings())
    return executor, scoped_root


@pytest.mark.asyncio
async def test_list_files(files_env, interactive_principal) -> None:
    executor, tmp_path = files_env
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub").mkdir()

    result = await executor.invoke(
        ToolCallRequest(tool_name="files.list", args={}, principal=interactive_principal)
    )
    assert result.success is True
    names = {e["name"] for e in result.data["entries"]}
    assert names == {"a.txt", "sub"}


@pytest.mark.asyncio
async def test_list_files_empty_folder(files_env, interactive_principal) -> None:
    executor, _ = files_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="files.list", args={}, principal=interactive_principal)
    )
    assert result.success is True
    assert result.message == "That folder is empty."


@pytest.mark.asyncio
async def test_read_small_file_no_pagination(files_env, interactive_principal) -> None:
    executor, tmp_path = files_env
    (tmp_path / "note.txt").write_text("Short note.")

    result = await executor.invoke(
        ToolCallRequest(tool_name="files.read", args={"path": "note.txt"}, principal=interactive_principal)
    )
    assert result.success is True
    assert result.message == "Short note."
    assert result.data["next_offset"] is None
    assert result.metadata["truncated"] is False


@pytest.mark.asyncio
async def test_read_large_file_paginates(files_env, interactive_principal) -> None:
    executor, tmp_path = files_env
    big_text = "x" * 10_000
    (tmp_path / "big.txt").write_text(big_text)

    first = await executor.invoke(
        ToolCallRequest(tool_name="files.read", args={"path": "big.txt"}, principal=interactive_principal)
    )
    assert first.success is True
    assert first.data["next_offset"] is not None
    assert first.metadata["truncated"] is True
    assert "call again with offset=" in first.message

    second = await executor.invoke(
        ToolCallRequest(
            tool_name="files.read",
            args={"path": "big.txt", "offset": first.data["next_offset"]},
            principal=interactive_principal,
        )
    )
    assert second.success is True
    assert second.data["next_offset"] is None  # reached the end


@pytest.mark.asyncio
async def test_read_path_traversal_denied(files_env, interactive_principal) -> None:
    executor, _ = files_env
    result = await executor.invoke(
        ToolCallRequest(
            tool_name="files.read", args={"path": "../../etc/passwd"}, principal=interactive_principal
        )
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED


@pytest.mark.asyncio
async def test_read_nonexistent_file(files_env, interactive_principal) -> None:
    executor, _ = files_env
    result = await executor.invoke(
        ToolCallRequest(tool_name="files.read", args={"path": "ghost.txt"}, principal=interactive_principal)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.NOT_FOUND


@pytest.mark.asyncio
async def test_read_unsupported_file_type(files_env, interactive_principal) -> None:
    executor, tmp_path = files_env
    (tmp_path / "video.mp4").write_bytes(b"binary")

    result = await executor.invoke(
        ToolCallRequest(tool_name="files.read", args={"path": "video.mp4"}, principal=interactive_principal)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.INVALID_ARGS


@pytest.mark.asyncio
async def test_files_read_requires_scope(files_env) -> None:
    from vision_ai.security.authorization import Origin, Principal

    executor, tmp_path = files_env
    (tmp_path / "note.txt").write_text("hi")
    no_scope = Principal(user_id="u", scopes=frozenset(), origin=Origin.USER_INTERACTIVE)

    result = await executor.invoke(
        ToolCallRequest(tool_name="files.read", args={"path": "note.txt"}, principal=no_scope)
    )
    assert result.success is False
    assert result.error_code is ErrorCode.PERMISSION_DENIED
