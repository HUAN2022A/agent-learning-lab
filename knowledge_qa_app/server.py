"""Run the personal knowledge QA app locally."""

import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.module_paths import install_learning_module_paths


def main() -> None:
    """Start the local QA server."""
    parser = argparse.ArgumentParser(description="Run the personal knowledge QA app.")
    parser.add_argument("--check", action="store_true", help="Validate imports and exit.")
    args = parser.parse_args()

    install_learning_module_paths()
    if args.check:
        __import__("knowledge_qa_app.app")
        print("Knowledge QA app import check passed.")
        return
    uvicorn.run("knowledge_qa_app.app:app", host="127.0.0.1", port=8010, reload=False)


if __name__ == "__main__":
    main()
