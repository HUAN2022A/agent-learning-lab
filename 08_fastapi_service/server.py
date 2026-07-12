"""Run the FastAPI service locally."""

import argparse
import sys
from pathlib import Path

import uvicorn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.module_paths import install_learning_module_paths


def main() -> None:
    """Start a local development server."""
    parser = argparse.ArgumentParser(description="Run the Agent Learning Lab API.")
    parser.add_argument("--check", action="store_true", help="Validate imports and exit.")
    args = parser.parse_args()

    install_learning_module_paths()
    if args.check:
        __import__("app")
        print("FastAPI service import check passed.")
        return
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False)


if __name__ == "__main__":
    main()
