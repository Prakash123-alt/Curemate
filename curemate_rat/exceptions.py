"""
CureMate RAT — Exception Hierarchy
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

All exceptions inherit from ``RATError`` so callers can catch
broadly or narrowly depending on recovery strategy.
"""

from __future__ import annotations


class RATError(Exception):
    """Base exception for every RAT failure."""


class RATConfigError(RATError):
    """Raised when configuration is invalid or missing."""


class RATProviderError(RATError):
    """Raised when the LLM provider fails (network, auth, rate-limit)."""


class RATTimeoutError(RATError):
    """Raised when an operation exceeds its deadline."""


class RATRetrieverError(RATError):
    """Raised when the retriever cannot return results."""


class RATParseError(RATError):
    """Raised when an LLM response cannot be parsed into the expected schema."""
