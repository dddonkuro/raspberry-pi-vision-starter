"""File tools (FILE-001, FILE-002, DOC-001).

Both operate through a single ``ScopedFileSystem`` (SEC-007) -- there is no
path in either tool that reaches ``open()``/``pathlib`` directly. DOC-002
(summarize) and DOC-003 (Q&A) have no tools of their own, matching the
precedent already set by MAIL-003 (Phase 4) and reminder/calendar
workflows generally: once ``files.read`` returns extracted text, answering
questions or summarizing it is model work over that text, not a separate
tool call.

``files.read`` paginates rather than returning an entire large document in
one call (DOC-002's "including large documents via chunking") -- a fixed
character window per call, with ``next_offset`` telling the caller how to
continue, is a deliberately simple stand-in for real chunking/retrieval
(MEM-006 vector retrieval is a SHOULD, and not built yet); nothing here
prevents swapping in a smarter chunker later without changing the tool's
contract.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

from .base import AssistantTool, ErrorCode, RiskLevel, ToolArgs, ToolMetadata, ToolResult
from ..files.extract import UnsupportedFileTypeError, extract_text
from ..files.scoped_fs import PathTraversalError

if TYPE_CHECKING:
    from ..files.scoped_fs import ScopedFileSystem

# Comfortably under the executor's default max_result_chars (8000) so a
# normal read isn't ALSO hitting the generic truncation backstop.
_CHUNK_CHARS = 6000


class ListFilesArgs(ToolArgs):
    path: str = "."


class ListFilesTool(AssistantTool):
    args_model = ListFilesArgs

    def __init__(self, fs: "ScopedFileSystem") -> None:
        self._fs = fs
        self.metadata = ToolMetadata(
            name="files.list",
            description="List files and folders under an approved directory.",
            category="files",
            read_only=True,
            requires_confirmation=False,
            permissions=("files.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=10.0,
        )

    async def execute(self, path: str = ".") -> ToolResult:
        try:
            entries = self._fs.list_dir(path)
        except PathTraversalError:
            return ToolResult(
                success=False, message="That path isn't inside an approved folder.",
                error_code=ErrorCode.PERMISSION_DENIED,
            )
        except (FileNotFoundError, NotADirectoryError):
            return ToolResult(
                success=False, message="That folder doesn't exist.", error_code=ErrorCode.NOT_FOUND,
            )
        data = [{"name": e.name, "is_dir": e.is_dir, "size": e.size} for e in entries]
        message = (
            "That folder is empty."
            if not entries
            else ", ".join(f"{e.name}{'/' if e.is_dir else ''}" for e in entries)
        )
        return ToolResult(success=True, data={"entries": data}, message=message)


class ReadFileArgs(ToolArgs):
    path: str
    offset: int = 0


class ReadFileTool(AssistantTool):
    args_model = ReadFileArgs

    def __init__(self, fs: "ScopedFileSystem") -> None:
        self._fs = fs
        self.metadata = ToolMetadata(
            name="files.read",
            description=(
                "Read the text content of a file under an approved folder. Supports "
                "TXT, Markdown, PDF, DOCX, PPTX, CSV, and XLSX. Large files are returned "
                "in chunks -- if the result says there's more, call again with the given "
                "offset to continue reading."
            ),
            category="files",
            read_only=True,
            requires_confirmation=False,
            permissions=("files.read",),
            risk_level=RiskLevel.LOW,
            timeout_s=20.0,
        )

    async def execute(self, path: str, offset: int = 0) -> ToolResult:
        try:
            resolved = self._fs.resolve(path)
        except PathTraversalError:
            return ToolResult(
                success=False, message="That path isn't inside an approved folder.",
                error_code=ErrorCode.PERMISSION_DENIED,
            )
        if not resolved.is_file():
            return ToolResult(success=False, message="That file doesn't exist.", error_code=ErrorCode.NOT_FOUND)

        try:
            text = extract_text(resolved)
        except UnsupportedFileTypeError as exc:
            return ToolResult(success=False, message=str(exc), error_code=ErrorCode.INVALID_ARGS)
        except Exception as exc:
            return ToolResult(
                success=False, message="Could not read that file.", error=str(exc),
                error_code=ErrorCode.PROVIDER_ERROR,
            )

        total = len(text)
        chunk = text[offset:offset + _CHUNK_CHARS]
        next_offset = offset + len(chunk)
        truncated = next_offset < total

        message = chunk
        if truncated:
            message += f"\n\n[showing characters {offset}-{next_offset} of {total}; call again with offset={next_offset} to continue]"

        return ToolResult(
            success=True,
            data={"path": path, "total_chars": total, "returned_chars": len(chunk), "next_offset": next_offset if truncated else None},
            message=message,
            metadata={"truncated": truncated},
        )
