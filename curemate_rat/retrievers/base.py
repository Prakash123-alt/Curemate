"""
CureMate RAT — Retriever ABC
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Any knowledge source that can return text snippets for a query
implements this interface.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List


class BaseRetriever(ABC):
    """Async interface for pluggable retrieval backends."""

    @abstractmethod
    async def retrieve(self, query: str, *, k: int = 3) -> List[str]:
        """Return up to *k* relevant text snippets for *query*.

        Args:
            query: Natural-language search query.
            k:     Maximum number of snippets to return.

        Returns:
            List of plain-text evidence strings (may be empty).

        Raises:
            RATRetrieverError: On unrecoverable backend failure.
        """
