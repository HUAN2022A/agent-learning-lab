"""Consistent logging setup for scripts and services."""

import logging

from shared.config import Settings, get_settings

_HANDLER_MARKER = "agent_learning_lab_handler"
_LOG_FORMAT = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"


def configure_logging(settings: Settings | None = None) -> logging.Logger:
    """Configure the root logger once and return it."""
    resolved_settings = settings or get_settings()
    root_logger = logging.getLogger()
    root_logger.setLevel(resolved_settings.log_level)

    if not any(getattr(handler, _HANDLER_MARKER, False) for handler in root_logger.handlers):
        handler = logging.StreamHandler()
        setattr(handler, _HANDLER_MARKER, True)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        root_logger.addHandler(handler)

    return root_logger
