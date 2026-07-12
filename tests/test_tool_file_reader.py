from pathlib import Path

from schemas import ReadTextFileArgs
from tools.file_reader import FileReaderConfig, read_text_file


def test_read_text_file_reads_utf8_file(tmp_path: Path) -> None:
    safe_dir = tmp_path / "safe"
    safe_dir.mkdir()
    (safe_dir / "note.txt").write_text("hello", encoding="utf-8")

    result = read_text_file(
        ReadTextFileArgs(path="note.txt"), FileReaderConfig(safe_dir=safe_dir, max_bytes=100)
    )

    assert result.ok
    assert result.data == {"path": "note.txt", "content": "hello"}


def test_read_text_file_rejects_path_traversal(tmp_path: Path) -> None:
    safe_dir = tmp_path / "safe"
    safe_dir.mkdir()
    (tmp_path / "secret.txt").write_text("secret", encoding="utf-8")

    result = read_text_file(
        ReadTextFileArgs(path="../secret.txt"), FileReaderConfig(safe_dir=safe_dir)
    )

    assert not result.ok
    assert result.error == "path traversal is not allowed"


def test_read_text_file_rejects_large_file(tmp_path: Path) -> None:
    safe_dir = tmp_path / "safe"
    safe_dir.mkdir()
    (safe_dir / "large.txt").write_text("too large", encoding="utf-8")

    result = read_text_file(
        ReadTextFileArgs(path="large.txt"), FileReaderConfig(safe_dir=safe_dir, max_bytes=3)
    )

    assert not result.ok
    assert result.error == "file is too large"
