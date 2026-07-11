"""Project-level exception hierarchy."""


class AgentLabError(Exception):
    """Base exception for all expected project errors."""


class ConfigurationError(AgentLabError):
    """Raised when required application configuration is missing or invalid."""


class LLMRequestError(AgentLabError):
    """Raised when an LLM request cannot be completed."""


class StructuredOutputError(LLMRequestError):
    """Raised when an LLM response cannot be parsed into the expected structure."""


class ToolExecutionError(AgentLabError):
    """Raised when an agent tool fails during execution."""


class AgentMaxStepsError(AgentLabError):
    """Raised when an agent loop reaches its configured step limit."""
