"""Shared fixtures for curemate_rat tests."""

from __future__ import annotations

import pytest

from curemate_rat.config import RATConfig
from curemate_rat.retrievers.callback import CallbackRetriever


@pytest.fixture()
def mock_config() -> RATConfig:
    """A config that always uses the mock provider."""
    return RATConfig.for_testing()


@pytest.fixture()
def dummy_retriever() -> CallbackRetriever:
    """Retriever that returns a canned evidence snippet."""

    async def _search(query: str) -> list[str]:
        return [
            f"[Guideline] AIIMS protocol for '{query[:40]}…': "
            "Monitor vitals q4h. Adjust dose per renal function."
        ]

    return CallbackRetriever(_search, timeout=5.0)
