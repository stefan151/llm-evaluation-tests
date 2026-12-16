"""Send command diagnostics to a file, stderr, or both."""

import logging
from contextlib import contextmanager
from pathlib import Path
from time import gmtime


@contextmanager
def debug_logging(enabled: bool, log_path: Path | None = None):
    """Collect this package's debug messages for one CLI run."""
    if not enabled and log_path is None:
        yield
        return

    handlers: list[logging.Handler] = []
    handler: logging.Handler
    if log_path is not None:
        handler = logging.FileHandler(log_path, encoding="utf-8", errors="backslashreplace")
        formatter = logging.Formatter("%(asctime)s.%(msecs)03dZ %(levelname)s %(name)s: %(message)s", "%Y-%m-%dT%H:%M:%S")
        formatter.converter = gmtime
        handler.setFormatter(formatter)
        handlers.append(handler)
    if enabled:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(levelname)s %(name)s: %(message)s"))
        handlers.append(handler)

    logger = logging.getLogger("llm_evaluation")
    previous_level, previous_propagation = logger.level, logger.propagate
    for handler in handlers:
        logger.addHandler(handler)
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    try:
        yield
    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()
        logger.setLevel(previous_level)
        logger.propagate = previous_propagation
