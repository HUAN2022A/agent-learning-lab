"""Small CLI demo for one-turn OpenAI-compatible tool calling."""

from executor import run_tool_calling_turn

from shared.config import get_settings
from shared.exceptions import LLMRequestError
from shared.logging_config import configure_logging


def main() -> None:
    """Run one prompt through the tool calling flow."""
    settings = get_settings()
    configure_logging(settings)
    user_input = input("Ask a tool-capable question> ").strip()
    if not user_input:
        print("Input cannot be empty.")
        return
    try:
        answer = run_tool_calling_turn(user_input, settings=settings)
    except LLMRequestError as exc:
        print(f"Request failed: {exc}")
        return
    print(answer)


if __name__ == "__main__":
    main()
