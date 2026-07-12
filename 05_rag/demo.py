"""Minimal command-line demo for local RAG."""

from pathlib import Path

from answering import extractive_answer
from rag_models import source_document_from_path
from vector_index import LocalVectorIndex


def main() -> None:
    """Index text files and answer one question with retrieved snippets."""
    docs_dir = Path("docs")
    documents = [
        source_document_from_path(path)
        for path in sorted(docs_dir.glob("*.md"))
        if path.is_file()
    ]
    if not documents:
        print("No markdown documents found in docs/.")
        return

    index = LocalVectorIndex()
    index.add_documents(documents)
    question = input("Question> ").strip()
    results = index.search(question, top_k=3)
    answer = extractive_answer(question, results)
    print(answer.answer)
    print("\nCitations:")
    for citation in answer.citations:
        print(f"- {citation.source_id} / {citation.chunk_id} score={citation.score:.3f}")


if __name__ == "__main__":
    main()
