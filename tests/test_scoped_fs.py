"""ScopedFileSystem (SEC-007, FILE-001) -- the single chokepoint every file
tool's path handling passes through."""
from __future__ import annotations

import pytest

from vision_ai.files.scoped_fs import PathTraversalError, ScopedFileSystem


def test_read_and_write_inside_root(tmp_path) -> None:
    fs = ScopedFileSystem([str(tmp_path)])
    fs.write_bytes("hello.txt", b"hi there")
    assert fs.read_bytes("hello.txt") == b"hi there"


def test_dotdot_traversal_rejected(tmp_path) -> None:
    outside = tmp_path.parent / "outside_secret.txt"
    outside.write_text("secret")
    fs = ScopedFileSystem([str(tmp_path)])
    with pytest.raises(PathTraversalError):
        fs.resolve("../outside_secret.txt")


def test_absolute_path_rejected(tmp_path) -> None:
    fs = ScopedFileSystem([str(tmp_path)])
    with pytest.raises(PathTraversalError):
        fs.resolve("/etc/passwd")


def test_home_relative_path_rejected(tmp_path) -> None:
    fs = ScopedFileSystem([str(tmp_path)])
    with pytest.raises(PathTraversalError):
        fs.resolve("~/.ssh/id_rsa")


def test_symlink_escape_rejected(tmp_path) -> None:
    root = tmp_path / "approved"
    root.mkdir()
    secret = tmp_path / "secret"
    secret.mkdir()
    (secret / "data.txt").write_text("top secret")

    link = root / "escape_link"
    try:
        link.symlink_to(secret)
    except OSError:
        pytest.skip("symlinks not supported in this environment")

    fs = ScopedFileSystem([str(root)])
    with pytest.raises(PathTraversalError):
        fs.resolve("escape_link/data.txt")


def test_nested_dotdot_via_subdirectory_rejected(tmp_path) -> None:
    root = tmp_path / "approved"
    (root / "sub").mkdir(parents=True)
    fs = ScopedFileSystem([str(root)])
    with pytest.raises(PathTraversalError):
        fs.resolve("sub/../../etc/passwd")


def test_write_creates_parent_directories_within_root(tmp_path) -> None:
    fs = ScopedFileSystem([str(tmp_path)])
    fs.write_bytes("reports/2026/summary.txt", b"data")
    assert (tmp_path / "reports" / "2026" / "summary.txt").read_bytes() == b"data"


def test_write_cannot_escape_root_via_nested_dotdot(tmp_path) -> None:
    root = tmp_path / "approved"
    root.mkdir()
    fs = ScopedFileSystem([str(root)])
    with pytest.raises(PathTraversalError):
        fs.write_bytes("../escape.txt", b"x")


def test_list_dir(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("a")
    (tmp_path / "sub").mkdir()
    fs = ScopedFileSystem([str(tmp_path)])
    entries = fs.list_dir(".")
    names = {e.name: e for e in entries}
    assert names["a.txt"].is_dir is False
    assert names["a.txt"].size == 1
    assert names["sub"].is_dir is True
    assert names["sub"].size is None


def test_list_dir_not_a_directory_raises(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("a")
    fs = ScopedFileSystem([str(tmp_path)])
    with pytest.raises(NotADirectoryError):
        fs.list_dir("a.txt")


def test_read_nonexistent_file_raises(tmp_path) -> None:
    fs = ScopedFileSystem([str(tmp_path)])
    with pytest.raises(FileNotFoundError):
        fs.read_bytes("does-not-exist.txt")


def test_exists(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("a")
    fs = ScopedFileSystem([str(tmp_path)])
    assert fs.exists("a.txt") is True
    assert fs.exists("missing.txt") is False
    assert fs.exists("../escape.txt") is False  # traversal -> False, not an exception


# --- multi-root resolution --------------------------------------------

def test_multi_root_prefers_root_where_file_actually_exists(tmp_path) -> None:
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()
    (root_b / "only_in_b.txt").write_text("here")

    fs = ScopedFileSystem([str(root_a), str(root_b)])
    resolved = fs.resolve("only_in_b.txt")
    assert resolved == (root_b / "only_in_b.txt").resolve()


def test_multi_root_write_defaults_to_first_root(tmp_path) -> None:
    root_a = tmp_path / "a"
    root_b = tmp_path / "b"
    root_a.mkdir()
    root_b.mkdir()

    fs = ScopedFileSystem([str(root_a), str(root_b)])
    resolved = fs.resolve("new_file.txt", for_write=True)
    assert resolved == (root_a / "new_file.txt").resolve()


def test_empty_roots_list_raises_at_construction() -> None:
    with pytest.raises(ValueError):
        ScopedFileSystem([])
