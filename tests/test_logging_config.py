"""Tests for logging configuration."""

import logging

from shared.config import Settings
from shared.logging_config import configure_logging


def test_configure_logging_does_not_duplicate_handler() -> None:
    root_logger = logging.getLogger()
    settings = Settings(log_level="DEBUG")

    configure_logging(settings)
    handler_count = len(root_logger.handlers)
    configure_logging(settings)

    assert len(root_logger.handlers) == handler_count
    assert root_logger.level == logging.DEBUG
