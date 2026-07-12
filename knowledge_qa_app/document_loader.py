"""Document loading for the personal knowledge QA app."""

from pathlib import Path

from pypdf import PdfReader

from knowledge_qa_app.models import DocumentFingerprint, LoadedDocument

SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


def scan_document_paths(docs_dir: Path) -> list[Path]:
    """Return supported document paths under a directory."""
    if not docs_dir.exists():
        return []
    return [
        path
        for path in sorted(docs_dir.rglob("*"))
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    ]


def fingerprint_path(path: Path, *, docs_dir: Path) -> DocumentFingerprint:
    """Build a document fingerprint from file metadata."""
    stat = path.stat()
    resolved_docs_dir = docs_dir.resolve()
    resolved_path = path.resolve()
    source_id = resolved_path.relative_to(resolved_docs_dir).as_posix()
    return DocumentFingerprint(
        source_id=source_id,
        path=str(resolved_path),
        suffix=resolved_path.suffix.lower(),
        size_bytes=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
    )


def load_documents(docs_dir: Path) -> list[LoadedDocument]:
    """Load all supported documents from a directory."""
    return [
        document
        for path in scan_document_paths(docs_dir)
        if (document := load_document(path, docs_dir=docs_dir)) is not None
    ]


def load_document(path: Path, *, docs_dir: Path) -> LoadedDocument | None:
    """Load a supported document, returning None for empty text."""
    fingerprint = fingerprint_path(path, docs_dir=docs_dir)
    if fingerprint.suffix in {".md", ".txt"}:
        text = path.read_text(encoding="utf-8")
    elif fingerprint.suffix == ".pdf":
        text = _extract_pdf_text(path)
    else:
        return None

    stripped = text.strip()
    if not stripped:
        return None
    return LoadedDocument(
        source_id=fingerprint.source_id,
        text=stripped,
        fingerprint=fingerprint,
    )


def _extract_pdf_text(path: Path) -> str:
    reader = PdfReader(str(path))
    page_texts = [page.extract_text() or "" for page in reader.pages]
    return "\n\n".join(page_texts)
