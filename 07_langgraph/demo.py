"""Minimal LangGraph agent demo."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from shared.module_paths import install_learning_module_paths

install_learning_module_paths()

from config import AgentConfig
from graph_runner import LangGraphAgentRunner

from shared.client import build_client


def main() -> None:
    """Run the LangGraph agent with the configured LLM service."""
    parser = argparse.ArgumentParser(description="Run the LangGraph agent demo.")
    parser.add_argument("--check", action="store_true", help="Validate imports and exit.")
    args = parser.parse_args()
    if args.check:
        print("LangGraph demo import check passed.")
        return

    config = AgentConfig()
    runner = LangGraphAgentRunner(config, client=build_client(config))
    result = runner.run(input("Task> ").strip())
    if result.ok:
        print(result.final_answer)
    else:
        print(f"{result.stop_reason}: {result.error}")


if __name__ == "__main__":
    main()
