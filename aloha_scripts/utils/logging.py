"""
Structured logging system for ALOHA.

Provides configurable logging with console/file output, JSON formatting,
rate-limited logging to prevent spam, and context managers for operation timing.
All dependencies are from the Python standard library.
"""

import json
import logging
import logging.handlers
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_ROOT_LOGGER_NAME = "aloha"

_CONSOLE_FORMAT = "[%(asctime)s] %(levelname)-8s %(name)s: %(message)s"
_CONSOLE_DATEFMT = "%H:%M:%S"

_FILE_FORMAT = (
    "%(asctime)s | %(levelname)-8s | %(name)s | %(filename)s:%(lineno)d | %(message)s"
)

_ROTATING_MAX_BYTES = 10 * 1024 * 1024  # 10 MB
_ROTATING_BACKUP_COUNT = 5


# ---------------------------------------------------------------------------
# JsonFormatter
# ---------------------------------------------------------------------------


class JsonFormatter(logging.Formatter):
    """
    JSON structured log formatter.

    Each log record is emitted as a single-line JSON object with the keys:
    ``timestamp``, ``level``, ``name``, ``message``, ``filename``, ``lineno``.
    If the record contains exception information an ``exception`` key is added.
    """

    def format(self, record: logging.LogRecord) -> str:
        """
        Format a log record as a single-line JSON string.

        Parameters
        ----------
        record : logging.LogRecord
            The log record to format.

        Returns
        -------
        str
            A single-line JSON string representing the log record.
        """
        message = record.getMessage()
        log_entry: Dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "name": record.name,
            "message": message,
            "filename": record.filename,
            "lineno": record.lineno,
        }

        if record.exc_info and record.exc_info[1] is not None:
            log_entry["exception"] = self.formatException(record.exc_info)

        return json.dumps(log_entry, ensure_ascii=False)


# ---------------------------------------------------------------------------
# setup_logging
# ---------------------------------------------------------------------------


def setup_logging(
    level: str = "INFO",
    log_dir: Optional[str] = None,
    name: str = _ROOT_LOGGER_NAME,
    console: bool = True,
    file: bool = True,
    json_format: bool = False,
) -> logging.Logger:
    """
    Configure and return a logger for the ALOHA system.

    Parameters
    ----------
    level : str
        Logging level name (e.g. ``"DEBUG"``, ``"INFO"``).
    log_dir : str, optional
        Directory for log files.  When provided **and** *file* is ``True``,
        a :class:`~logging.handlers.RotatingFileHandler` is attached.
    name : str
        Logger name.  Defaults to ``"aloha"``.
    console : bool
        If ``True`` a :class:`~logging.StreamHandler` is added for console
        output.
    file : bool
        If ``True`` and *log_dir* is not ``None``, enable file logging with
        rotation.
    json_format : bool
        If ``True`` use :class:`JsonFormatter` for all handlers; otherwise
        use human-readable formatters.

    Returns
    -------
    logging.Logger
        The configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))

    # Avoid duplicate handlers on repeated calls
    logger.handlers.clear()

    # -- Console handler ---------------------------------------------------
    if console:
        console_handler = logging.StreamHandler()
        if json_format:
            console_handler.setFormatter(JsonFormatter())
        else:
            console_handler.setFormatter(
                logging.Formatter(_CONSOLE_FORMAT, datefmt=_CONSOLE_DATEFMT)
            )
        logger.addHandler(console_handler)

    # -- File handler (rotating) -------------------------------------------
    if file and log_dir is not None:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.handlers.RotatingFileHandler(
            filename=str(log_path / f"{name}.log"),
            maxBytes=_ROTATING_MAX_BYTES,
            backupCount=_ROTATING_BACKUP_COUNT,
        )
        if json_format:
            file_handler.setFormatter(JsonFormatter())
        else:
            file_handler.setFormatter(logging.Formatter(_FILE_FORMAT))
        logger.addHandler(file_handler)

    return logger


# ---------------------------------------------------------------------------
# get_logger
# ---------------------------------------------------------------------------


def get_logger(name: str) -> logging.Logger:
    """
    Return a child logger under the ``"aloha"`` namespace.

    If the root ``"aloha"`` logger has not been configured yet (i.e. it has
    no handlers), :func:`setup_logging` is called with default arguments to
    bootstrap a sensible configuration.

    Parameters
    ----------
    name : str
        Suffix appended to ``"aloha."`` to form the full logger name.
        For example ``get_logger("vision")`` returns the logger named
        ``"aloha.vision"``.

    Returns
    -------
    logging.Logger
        A child logger instance.
    """
    root = logging.getLogger(_ROOT_LOGGER_NAME)
    if not root.handlers:
        setup_logging()
    return logging.getLogger(f"{_ROOT_LOGGER_NAME}.{name}")


# ---------------------------------------------------------------------------
# LogContext – context manager for operation timing
# ---------------------------------------------------------------------------


class LogContext:
    """
    Context manager that logs the start, duration, and outcome of an operation.

    Parameters
    ----------
    logger : logging.Logger
        Logger instance used to emit messages.
    operation : str
        Human-readable description of the operation being timed.
    level : int
        Logging level for the *started* and *completed* messages.
        Failures are always logged at ``ERROR`` level.

    Examples
    --------
    >>> import logging
    >>> log = get_logger("demo")
    >>> with LogContext(log, "calibration"):
    ...     pass  # do work
    """

    def __init__(
        self,
        logger: logging.Logger,
        operation: str,
        level: int = logging.INFO,
    ) -> None:
        self.logger = logger
        self.operation = operation
        self.level = level
        self._start: float = 0.0

    def __enter__(self) -> "LogContext":
        self._start = time.monotonic()
        self.logger.log(self.level, "%s started", self.operation)
        return self

    def __exit__(
        self,
        exc_type: Optional[type],
        exc_val: Optional[BaseException],
        exc_tb: Optional[Any],
    ) -> None:
        elapsed = time.monotonic() - self._start
        if exc_val is not None:
            self.logger.error(
                "%s failed after %.3fs: %s",
                self.operation,
                elapsed,
                exc_val,
            )
        else:
            self.logger.log(
                self.level,
                "%s completed in %.3fs",
                self.operation,
                elapsed,
            )


# ---------------------------------------------------------------------------
# RateLimitedLogger – suppress repeated identical messages
# ---------------------------------------------------------------------------


class RateLimitedLogger:
    """
    Wrapper around a :class:`logging.Logger` that suppresses repeated
    identical messages within a configurable time window.

    Tracking is based on the *message template* string (the ``msg`` argument
    before ``%``-formatting) so that messages differing only in their
    parameters are still considered identical.

    Parameters
    ----------
    logger : logging.Logger
        The underlying logger to forward messages to.
    min_interval : float
        Minimum number of seconds that must elapse before the same message
        template is emitted again.

    Examples
    --------
    >>> import logging
    >>> rl = RateLimitedLogger(get_logger("sensor"), min_interval=2.0)
    >>> rl.warning("Sensor %s timeout", "cam0")  # logged
    >>> rl.warning("Sensor %s timeout", "cam1")  # suppressed (same template)
    """

    def __init__(
        self,
        logger: logging.Logger,
        min_interval: float = 1.0,
    ) -> None:
        self.logger = logger
        self.min_interval = min_interval
        self._last_logged: Dict[str, float] = {}

    def log(self, level: int, msg: str, *args: Any, **kwargs: Any) -> None:
        """
        Log *msg* at *level* if the minimum interval has elapsed.

        Parameters
        ----------
        level : int
            Logging level (e.g. ``logging.INFO``).
        msg : str
            Message template string (may contain ``%``-style placeholders).
        *args
            Positional arguments forwarded to the underlying logger.
        **kwargs
            Keyword arguments forwarded to the underlying logger.
        """
        now = time.monotonic()
        last = self._last_logged.get(msg)
        if last is not None and (now - last) < self.min_interval:
            return
        self._last_logged[msg] = now
        self.logger.log(level, msg, *args, **kwargs)

    # -- Convenience methods -----------------------------------------------

    def info(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log at ``INFO`` level with rate limiting."""
        self.log(logging.INFO, msg, *args, **kwargs)

    def warning(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log at ``WARNING`` level with rate limiting."""
        self.log(logging.WARNING, msg, *args, **kwargs)

    def error(self, msg: str, *args: Any, **kwargs: Any) -> None:
        """Log at ``ERROR`` level with rate limiting."""
        self.log(logging.ERROR, msg, *args, **kwargs)
