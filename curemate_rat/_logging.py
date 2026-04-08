"""
CureMate RAT — Structured Logging
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Provides a pre-configured logger with optional correlation-ID support
so every log line from a single RAT run can be traced end-to-end.
"""

from __future__ import annotations

import logging
import uuid
from contextvars import ContextVar

# ── correlation ID (set once per engine.run() call) ─────────────────────
_correlation_id: ContextVar[str] = ContextVar("rat_correlation_id", default="")


def new_correlation_id() -> str:
    """Generate and store a fresh correlation ID for the current async context."""
    cid = uuid.uuid4().hex[:12]
    _correlation_id.set(cid)
    return cid


def get_correlation_id() -> str:
    return _correlation_id.get()


# ── Formatter ───────────────────────────────────────────────────────────
class _RATFormatter(logging.Formatter):
    """Prefixes every message with ``[RAT:<cid>]`` when a correlation ID is set."""

    _base_fmt = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
    _date_fmt = "%Y-%m-%d %H:%M:%S"

    def format(self, record: logging.LogRecord) -> str:  # noqa: A003
        cid = get_correlation_id()
        if cid:
            record.msg = f"[RAT:{cid}] {record.msg}"
        self._style._fmt = self._base_fmt
        self.datefmt = self._date_fmt
        return super().format(record)


# ── Public helper ───────────────────────────────────────────────────────
_configured = False


def get_logger(name: str = "curemate_rat") -> logging.Logger:
    """Return a logger namespaced under ``curemate_rat``."""
    global _configured
    logger = logging.getLogger(name)

    if not _configured:
        handler = logging.StreamHandler()
        handler.setFormatter(_RATFormatter())
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        logger.propagate = False
        _configured = True

    return logger
