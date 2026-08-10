"""Scoped filesystem access (SEC-007, FILE-001).

File tools never touch ``pathlib``/``open()`` directly -- every path they
handle passes through :meth:`ScopedFileSystem.resolve`, which compares the
*resolved* (symlink-followed) path against every configured allowed root
and rejects anything that doesn't land inside one of them. This is the
file-access equivalent of Invariant I-1 (TDD §3): one chokepoint, not a
convention each tool has to remember to apply.

Rejection covers three escape routes, all via the same mechanism
(``Path.resolve()`` + ``Path.relative_to()``), not three separate checks:
``..`` traversal, an absolute path substituted for what should be a
relative one, and a symlink inside an allowed root pointing outside it.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path, PurePosixPath


class PathTraversalError(Exception):
    """Raised when a requested path resolves outside every configured
    allowed root -- never leaks *why* beyond that (no partial path
    echoed back that might help probe the real filesystem layout)."""


@dataclass(frozen=True)
class FileEntry:
    name: str
    is_dir: bool
    size: int | None  # None for directories


class ScopedFileSystem:
    def __init__(self, allowed_roots: list[str] | tuple[str, ...]) -> None:
        if not allowed_roots:
            raise ValueError("ScopedFileSystem requires at least one allowed root.")
        self._roots = tuple(Path(root).resolve() for root in allowed_roots)

    @property
    def roots(self) -> tuple[Path, ...]:
        return self._roots

    def resolve(self, relative_path: str, *, for_write: bool = False) -> Path:
        """Resolve *relative_path* against the allowed roots.

        For reads (``for_write=False``), prefers whichever root actually
        contains the file when more than one is configured. For writes (or
        when nothing exists yet under any root), resolves against the
        first configured root -- a deliberate, documented convention
        rather than an error, since a create operation has no existing
        file to disambiguate by.
        """
        if PurePosixPath(relative_path).is_absolute() or relative_path.startswith("~"):
            raise PathTraversalError("Absolute or home-relative paths are not allowed.")

        candidates: list[Path] = []
        for root in self._roots:
            attempt = (root / relative_path).resolve()
            try:
                attempt.relative_to(root)
            except ValueError:
                continue  # escaped this root (.. traversal or symlink) -- try the next
            candidates.append(attempt)

        if not candidates:
            raise PathTraversalError(f"'{relative_path}' is outside all configured allowed roots.")

        if not for_write:
            for candidate in candidates:
                if candidate.exists():
                    return candidate

        return candidates[0]

    def list_dir(self, relative_path: str = ".") -> list[FileEntry]:
        directory = self.resolve(relative_path)
        if not directory.is_dir():
            raise NotADirectoryError(str(relative_path))
        entries = []
        for child in sorted(directory.iterdir(), key=lambda p: p.name):
            entries.append(FileEntry(
                name=child.name,
                is_dir=child.is_dir(),
                size=None if child.is_dir() else child.stat().st_size,
            ))
        return entries

    def read_bytes(self, relative_path: str) -> bytes:
        path = self.resolve(relative_path)
        if not path.is_file():
            raise FileNotFoundError(str(relative_path))
        return path.read_bytes()

    def write_bytes(self, relative_path: str, data: bytes) -> Path:
        path = self.resolve(relative_path, for_write=True)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    def exists(self, relative_path: str) -> bool:
        try:
            return self.resolve(relative_path).exists()
        except PathTraversalError:
            return False
