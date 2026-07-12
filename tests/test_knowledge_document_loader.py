"""Tests for personal knowledge document loading."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from knowledge_qa_app import document_loader
from knowledge_qa_app.document_loader import load_document, load_documents, scan_document_paths


def test_load_documents_reads_markdown_and_text(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "guide.md").write_text("# Guide\nUse RAG.", encoding="utf-8")
    (docs / "note.txt").write_text("Personal note.", encoding="utf-8")
    (docs / "skip.csv").write_text("ignored", encoding="utf-8")

    loaded = load_documents(docs)

    assert {document.source_id for document in loaded} == {"guide.md", "note.txt"}
    assert all(document.fingerprint.size_bytes > 0 for document in loaded)


def test_scan_document_paths_skips_unsupported_files(tmp_path: Path) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "one.md").write_text("one", encoding="utf-8")
    (docs / "table.csv").write_text("two", encoding="utf-8")

    paths = scan_document_paths(docs)

    assert [path.name for path in paths] == ["one.md"]


def test_load_document_reads_pdf_with_pypdf(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    docs = tmp_path / "docs"
    docs.mkdir()
    pdf = docs / "manual.pdf"
    pdf.write_bytes(b"%PDF test")

    class FakePdfReader:
        def __init__(self, _: str) -> None:
            self.pages = [
                SimpleNamespace(extract_text=lambda: "Page one"),
                SimpleNamespace(extract_text=lambda: "Page two"),
            ]

    monkeypatch.setattr(document_loader, "PdfReader", FakePdfReader)

    loaded = load_document(pdf, docs_dir=docs)

    assert loaded is not None
    assert loaded.source_id == "manual.pdf"
    assert loaded.text == "Page one\n\nPage two"
