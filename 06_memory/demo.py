"""Minimal demo for short-term and long-term memory."""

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
