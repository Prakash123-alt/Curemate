"""
CureMate RAT — Callback Retriever
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Wraps any ``async (str) -> list[str]`` callable into a ``BaseRetriever``.
This is the easiest way to plug an existing search function (e.g. the
medcure AIIMS RAG) into the RAT engine without writing a full class.

Usage::

    async def my_search(query: str) -> list[str]:
        docs = await my_vectorstore.search(query)
        return [d.page_content for d in docs]

    retriever = CallbackRetriever(my_search)
"""

from __future__ import annotations

import asyncio
from typing import Awaitable, Callable, List, Union

from curemate_rat._logging import get_logger
from curemate_rat.exceptions import RATRetrieverError
from curemate_rat.retrievers.base import BaseRetriever

logger = get_logger(__name__)

# Type alias — the callback may accept only query, or query + k
_SimpleCallback = Callable[[str], Awaitable[List[str]]]
_KCallback = Callable[[str, int], Awaitable[List[str]]]


class CallbackRetriever(BaseRetriever):
    """Adapts a plain async function into the ``BaseRetriever`` protocol.

    The wrapped callable may have either signature::

        async def fn(query: str) -> list[str]
        async def fn(query: str, k: int) -> list[str]

    If the callable raises, the error is wrapped in ``RATRetrieverError``
    and logged.
    """

    def __init__(
        self,
        callback: Union[_SimpleCallback, _KCallback],
        *,
        timeout: float = 15.0,
    ) -> None:
        self._callback = callback
        self._timeout = timeout

    async def retrieve(self, query: str, *, k: int = 3) -> List[str]:
        try:
            # Attempt to call with (query, k); fall back to (query,)
            try:
                coro = self._callback(query, k)  # type: ignore[call-arg]
            except TypeError:
                coro = self._callback(query)  # type: ignore[call-arg]

            results = await asyncio.wait_for(coro, timeout=self._timeout)
            logger.info("Retriever returned %d snippets for: %s", len(results), query[:80])
            return results

        except asyncio.TimeoutError as exc:
            raise RATRetrieverError(
                f"Retriever timed out after {self._timeout}s"
            ) from exc
        except RATRetrieverError:
            raise
        except Exception as exc:
            raise RATRetrieverError(f"Retriever failed: {exc}") from exc
