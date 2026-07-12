"""Minimal demo for short-term and long-term memory."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.module_paths import install_learning_module_paths

install_learning_module_paths()

from manager import MemoryManager


def main() -> None:
    """Run a small in-memory memory demo."""
    manager = MemoryManager()
    manager.record_turn("I am learning agent engineering.", "Great, we can build step by step.")
    manager.remember(
        "The user is learning agent engineering through progressive modules.",
        tags=["learning", "agents"],
        salience=0.9,
    )
    context = manager.build_prompt_context("What is the user learning?", top_k=3)
    print(context)


if __name__ == "__main__":
    main()
