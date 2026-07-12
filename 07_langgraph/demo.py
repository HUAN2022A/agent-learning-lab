"""Minimal LangGraph agent demo."""

from config import AgentConfig
from graph_runner import LangGraphAgentRunner

from shared.client import build_client


def main() -> None:
    """Run the LangGraph agent with the configured LLM service."""
    config = AgentConfig()
    runner = LangGraphAgentRunner(config, client=build_client(config))
    result = runner.run(input("Task> ").strip())
    if result.ok:
        print(result.final_answer)
    else:
        print(f"{result.stop_reason}: {result.error}")


if __name__ == "__main__":
    main()
