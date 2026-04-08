"""
Tests for the Composite Retriever with evidence scoring.
"""

from __future__ import annotations

import pytest

from curemate_rat.retrievers.base import BaseRetriever
from curemate_rat.retrievers.composite import CompositeRetriever, ScoredEvidence


# ── Helpers ──────────────────────────────────────────────────────────────

class _MockGraphRetriever(BaseRetriever):
    """Simulates Neo4j graph retriever output."""

    async def retrieve(self, query: str, k: int = 10) -> list[str]:
        return [
            "[DRUG INTERACTION — SEVERE] Aspirin + Warfarin: Significantly increased bleeding risk. "
            "Mechanism: Both affect coagulation cascade. "
            "Recommendation: Monitor INR closely. (Source: FDA, Evidence: A)",
            "[CONTRAINDICATION — SEVERE] Metformin in Chronic Kidney Disease: "
            "Metformin accumulates — lactic acidosis risk. "
            "Recommendation: Contraindicated if eGFR < 30. (Source: AIIMS, Evidence: A)",
            "[CYP450 CONFLICT] Amiodarone is a inhibitor of CYP3A4, which metabolises Simvastatin. "
            "Predicted effect: Increased Simvastatin levels — toxicity risk. "
            "Recommendation: Monitor for Simvastatin toxicity.",
        ]


class _MockTextRetriever(BaseRetriever):
    """Simulates pgvector text RAG output."""

    async def retrieve(self, query: str, k: int = 10) -> list[str]:
        return [
            "AIIMS Guideline: For T2DM with CKD, prefer DPP4 inhibitors or insulin over metformin. "
            "Monitor eGFR quarterly.",
            "Protocol: Anticoagulation in AF — prefer DOACs over warfarin when CrCl > 30 mL/min.",
        ]


class _SlowRetriever(BaseRetriever):
    """Simulates a retriever that times out."""

    async def retrieve(self, query: str, k: int = 10) -> list[str]:
        import asyncio
        await asyncio.sleep(100)  # Will be cancelled by timeout
        return ["should not appear"]


class _FailingRetriever(BaseRetriever):
    """Simulates a retriever that raises."""

    async def retrieve(self, query: str, k: int = 10) -> list[str]:
        raise RuntimeError("Connection refused")


# ── Tests ────────────────────────────────────────────────────────────────

@pytest.mark.asyncio
class TestCompositeRetriever:
    async def test_combines_multiple_sources(self):
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)
        composite.add("text", _MockTextRetriever(), weight=0.7)

        results = await composite.retrieve("drug interactions for Aspirin, Warfarin")
        assert len(results) >= 3  # At least 3 graph + 2 text (some may be deduped)

    async def test_scored_evidence_has_source(self):
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)
        composite.add("text", _MockTextRetriever(), weight=0.7)

        scored = await composite.retrieve_scored("drug interactions")
        assert len(scored) >= 3
        sources = {e.source for e in scored}
        assert "graph" in sources
        assert "text" in sources

    async def test_severity_boosts_score(self):
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)
        composite.add("text", _MockTextRetriever(), weight=0.7)

        scored = await composite.retrieve_scored("drug interactions")
        # Graph evidence with SEVERE should score higher than text evidence
        graph_scores = [e.score for e in scored if e.source == "graph"]
        text_scores = [e.score for e in scored if e.source == "text"]
        assert max(graph_scores) > max(text_scores)

    async def test_evidence_type_classification(self):
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)

        scored = await composite.retrieve_scored("interactions")
        types = {e.evidence_type for e in scored}
        assert "drug_interaction" in types
        assert "contraindication" in types

    async def test_timeout_handled_gracefully(self):
        composite = CompositeRetriever()
        composite.add("slow", _SlowRetriever(), weight=1.0, timeout=0.1)
        composite.add("fast", _MockTextRetriever(), weight=0.7)

        results = await composite.retrieve("query")
        # Should still get results from the fast retriever
        assert len(results) >= 1

    async def test_failure_handled_gracefully(self):
        composite = CompositeRetriever()
        composite.add("failing", _FailingRetriever(), weight=1.0)
        composite.add("working", _MockTextRetriever(), weight=0.7)

        results = await composite.retrieve("query")
        assert len(results) >= 1

    async def test_empty_when_no_retrievers(self):
        composite = CompositeRetriever()
        results = await composite.retrieve("query")
        assert results == []

    async def test_deduplication(self):
        class _DuplicateRetriever(BaseRetriever):
            async def retrieve(self, query: str, k: int = 10) -> list[str]:
                return ["Exact same evidence snippet", "Exact same evidence snippet"]

        composite = CompositeRetriever()
        composite.add("dup", _DuplicateRetriever(), weight=1.0)

        results = await composite.retrieve("query")
        assert len(results) == 1

    async def test_source_count(self):
        composite = CompositeRetriever()
        assert composite.source_count == 0
        composite.add("a", _MockTextRetriever())
        assert composite.source_count == 1
        composite.add("b", _MockGraphRetriever())
        assert composite.source_count == 2

    async def test_fluent_chaining(self):
        composite = (
            CompositeRetriever()
            .add("a", _MockTextRetriever(), weight=0.7)
            .add("b", _MockGraphRetriever(), weight=1.0)
        )
        assert composite.source_count == 2
