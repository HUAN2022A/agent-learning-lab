"""Interactive demo for the multi-step agent loop."""

import sys
from pathlib import Path

MODULE_DIR = Path(__file__).resolve().parent
TOOL_CALLING_DIR = MODULE_DIR.parent / "03_tool_calling"
if str(TOOL_CALLING_DIR) not in sys.path:
    sys.path.insert(0, str(TOOL_CALLING_DIR))


def main() -> None:
    """Run an interactive agent loop demo."""
    from config import AgentConfig
    from openai import OpenAI
    from runner import AgentRunner

    from shared.config import get_settings
    from shared.exceptions import LLMRequestError
    from shared.logging_config import configure_logging

    settings = get_settings()
    configure_logging(settings)
    config = AgentConfig.model_validate(settings.model_dump())
    client = OpenAI(
        api_key=settings.llm_api_key.get_secret_value() if settings.llm_api_key else "",
        base_url=settings.llm_base_url,
        timeout=settings.llm_timeout_seconds,
        max_retries=settings.llm_max_retries,
    )

    while True:
        try:
            user_input = input("Ask agent> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("Bye.")
            return
        if not user_input:
            print("Input cannot be empty.")
            continue
        if user_input == "/exit":
            print("Bye.")
            return

        runner = AgentRunner(config, client=client)
        try:
            result = runner.run(user_input)
        except LLMRequestError as exc:
            print(f"Request failed: {exc}")
            continue

        for event in result.trace.events:
            print(f"[{event.event}] {event.detail}")
        if result.ok and result.final_answer:
            print(result.final_answer)
        else:
            print(f"Stopped: {result.stop_reason} | {result.error}")


if __name__ == "__main__":
    main()
