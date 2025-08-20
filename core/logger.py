import logging
import os
from datetime import datetime
from logging import Logger
from logging.handlers import TimedRotatingFileHandler

from core.config import settings

try:
    from colorlog import ColoredFormatter

    COLORLOG_AVAILABLE = True
except ImportError:
    COLORLOG_AVAILABLE = False

# Format strings
LOG_FORMAT = (
    "%(log_color)s# %(levelname)-8s [%(asctime)s] - %(filename)s "
    "(%(lineno)d) - %(name)s -\n%(message)s"
)
LOG_DATEFMT = "%Y-%m-%d %H:%M:%S.%f"

LOG_COLORS = {
    "DEBUG": "cyan",
    "INFO": "green",
    "WARNING": "yellow",
    "ERROR": "red",
    "CRITICAL": "bold_red",
}


class MicrosecondFormatter(logging.Formatter):
    """Formatter with microsecond support."""

    def formatTime(self, record, datefmt=None):
        dt = datetime.fromtimestamp(record.created)
        return dt.strftime(datefmt or "%Y-%m-%d %H:%M:%S.%f")


class LevelFilter(logging.Filter):
    """Filter for a specific log level."""

    def __init__(self, level: int):
        self.level = level

    def filter(self, record: logging.LogRecord) -> bool:
        return record.levelno == self.level


def _get_rotating_file_handler(
    filename: str,
    level: int,
    formatter: logging.Formatter,
    filter_: logging.Filter = None,
) -> TimedRotatingFileHandler:
    """Creates a daily rotating file handler."""
    handler = TimedRotatingFileHandler(
        filename,
        when="midnight",
        interval=1,
        backupCount=7,
        encoding="utf-8",
        utc=False,
    )
    handler.setLevel(level)
    handler.setFormatter(formatter)
    if filter_:
        handler.addFilter(filter_)
    return handler


def configure_logger(
    name: str = __name__,
    log_level: str = None,
    log_to_file: bool = True,
    log_dir: str = "logs",
) -> Logger:
    """Configures a logger with console and optional file output."""

    log = logging.getLogger(name)
    level = logging.DEBUG
    log.setLevel(level)

    level_name_console = log_level or settings.logger.level
    level_console = getattr(logging, level_name_console, logging.DEBUG)

    # Always ensure log directory exists
    os.makedirs(log_dir, exist_ok=True)

    if not log.handlers:
        # Console formatter
        if COLORLOG_AVAILABLE:
            formatter = ColoredFormatter(
                LOG_FORMAT,
                datefmt=LOG_DATEFMT,
                log_colors=LOG_COLORS,
                reset=True,
            )
        else:
            formatter = MicrosecondFormatter(
                LOG_FORMAT,
                datefmt=LOG_DATEFMT,
            )

        # File formatter
        file_formatter = MicrosecondFormatter(
            "[%(levelname)-8s] %(asctime)s - %(filename)s:%(lineno)d - %(name)s - %(message)s",
            datefmt=LOG_DATEFMT,
        )

        # Console handler
        console_handler = logging.StreamHandler()
        console_handler.setLevel(level_console)
        console_handler.setFormatter(formatter)
        log.addHandler(console_handler)

        # File handlers
        if log_to_file:
            log.addHandler(
                _get_rotating_file_handler(
                    os.path.join(log_dir, "debug.log"),
                    level=logging.DEBUG,
                    formatter=file_formatter,
                )
            )

            log.addHandler(
                _get_rotating_file_handler(
                    os.path.join(log_dir, "info.log"),
                    level=logging.INFO,
                    formatter=file_formatter,
                    filter_=LevelFilter(logging.INFO),
                )
            )

            log.addHandler(
                _get_rotating_file_handler(
                    os.path.join(log_dir, "warning.log"),
                    level=logging.WARNING,
                    formatter=file_formatter,
                    filter_=LevelFilter(logging.WARNING),
                )
            )

            log.addHandler(
                _get_rotating_file_handler(
                    os.path.join(log_dir, "error.log"),
                    level=logging.ERROR,
                    formatter=file_formatter,
                    filter_=LevelFilter(logging.ERROR),
                )
            )

            log.addHandler(
                _get_rotating_file_handler(
                    os.path.join(log_dir, "critical.log"),
                    level=logging.CRITICAL,
                    formatter=file_formatter,
                    filter_=LevelFilter(logging.CRITICAL),
                )
            )

    return log
