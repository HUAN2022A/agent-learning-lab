"""Interactive command-line demo for multi-turn LLM chat."""

from collections.abc import Callable

from chat import request_completion
from conversation import Conversation

from shared.config import get_settings
from shared.exceptions import ConfigurationError, LLMRequestError
from shared.logging_config import configure_logging

SYSTEM_PROMPT = "You are a helpful assistant. Answer clearly and concisely."
COMMAND_HELP = "Commands: /help, /history, /clear, /exit"


def display_history(conversation: Conversation, output: Callable[[str], None] = print) -> None:
    """Print the current conversation history without exposing configuration."""
    for index, message in enumerate(conversation.get_messages(), start=1):
        output(f"{index}. [{message['role']}] {message['content']}")


def run_chat(
    input_reader: Callable[[str], str] = input,
    output: Callable[[str], None] = print,
) -> None:
    """Run the interactive command loop until the user exits."""
    settings = get_settings()
    configure_logging(settings)
    conversation = Conversation(SYSTEM_PROMPT)
    output(f"Agent Learning Lab chat | model: {settings.llm_model}")
    output(COMMAND_HELP)

    while True:
        try:
            user_input = input_reader("You> ").strip()
        except (EOFError, KeyboardInterrupt):
            output("\nBye.")
            return

        if not user_input:
            output("Input cannot be empty. Type /help for available commands.")
            continue
        if user_input == "/exit":
            output("Bye.")
            return
        if user_input == "/clear":
            conversation.clear()
            output("Conversation history cleared.")
            continue
        if user_input == "/history":
            display_history(conversation, output)
            continue
        if user_input == "/help":
            output(COMMAND_HELP)
            continue
        if user_input.startswith("/"):
            output("Unknown command. Type /help for available commands.")
            continue

        conversation.add_user_message(user_input)
        try:
            assistant_message = request_completion(conversation, settings=settings)
        except (ConfigurationError, LLMRequestError) as exc:
            output(f"Request failed: {exc}")
            continue
        output(f"Assistant> {assistant_message}")


if __name__ == "__main__":
    run_chat()
