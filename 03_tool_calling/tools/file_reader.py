"""Safe UTF-8 text file reader restricted to a configured directory."""

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field
from schemas import ReadTextFileArgs, ToolResult

MAX_TEXT_FILE_BYTES = 64 * 1024


class FileReaderConfig(BaseModel):
    """Runtime safety settings for read_text_file."""

    model_config = ConfigDict(extra="forbid")
    safe_dir: Path = Field(default_factory=lambda: Path.cwd() / "data")
    max_bytes: int = Field(default=MAX_TEXT_FILE_BYTES, gt=0, le=1_000_000)


def read_text_file(args: ReadTextFileArgs, config: FileReaderConfig | None = None) -> ToolResult:
    """Read a UTF-8 text file after path and size validation."""
    resolved_config = config or FileReaderConfig()
    safe_dir = resolved_config.safe_dir.resolve()
    target = (safe_dir / args.path).resolve()

    if not _is_relative_to(target, safe_dir):
        return ToolResult(ok=False, tool="read_text_file", error="path traversal is not allowed")
    if not target.exists():
        return ToolResult(ok=False, tool="read_text_file", error="file does not exist")
    if not target.is_file():
        return ToolResult(ok=False, tool="read_text_file", error="path is not a file")
    if target.stat().st_size > resolved_config.max_bytes:
        return ToolResult(ok=False, tool="read_text_file", error="file is too large")

    try:
        content = target.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return ToolResult(ok=False, tool="read_text_file", error="file is not valid UTF-8 text")

    return ToolResult(
        ok=True,
        tool="read_text_file",
        data={"path": args.path, "content": content},
    )


def _is_relative_to(path: Path, parent: Path) -> bool:
    try:
        path.relative_to(parent)
    except ValueError:
        return False
    return True
