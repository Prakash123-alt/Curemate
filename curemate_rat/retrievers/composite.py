"""
CureMate RAT — Composite Retriever with Evidence Scoring
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Combines multiple retriever sources (Neo4j KG, pgvector text, APIs)
into a single unified retriever that:

1. Fans out to all registered sub-retrievers **concurrently**
2. Scores & ranks each evidence snippet by source reliability and type
3. Deduplicates near-identical snippets
4. Returns top-k ranked evidence

Evidence scoring heuristic
--------------------------
Each snippet gets a score based on:
  - Source weight (graph evidence > text RAG > generic search)
  - Severity boost (contraindicated/severe findings rank higher)
  - Evidence level (A > B > C)

The composite retriever implements ``BaseRetriever``, so the engine
treats it like any other retriever.

Usage::

    composite = CompositeRetriever()
    composite.add("neo4j_kg", neo4j_retriever, weight=1.0)
    composite.add("aiims_rag", rag_retriever, weight=0.7)

    evidence = await composite.retrieve("drug interactions for...", k=15)
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from curemate_rat._logging import get_logger
from curemate_rat.retrievers.base import BaseRetriever

logger = get_logger(__name__)


@dataclass(frozen=True)
class ScoredEvidence:
    """A single evidence snippet with its computed relevance score."""

    text: str
    score: float
    source: str
    evidence_type: str = ""  # e.g. "drug_interaction", "contraindication", "guideline"

    def __str__(self) -> str:
        return self.text


@dataclass
class _RetrieverEntry:
    """Internal registration of a sub-retriever."""
    name: str
    retriever: BaseRetriever
    weight: float = 1.0
    timeout: float = 15.0


class CompositeRetriever(BaseRetriever):
    """Fan-out retriever that combines multiple sources with evidence scoring.

    Evidence from higher-weight sources is scored higher.  Within each
    source, severity-based keywords boost the score further.
    """

    def __init__(self, *, dedup_threshold: float = 0.85) -> None:
        self._entries: List[_RetrieverEntry] = []
        self._dedup_threshold = dedup_threshold

    # ── Registration ─────────────────────────────────────────────────
    def add(
        self,
        name: str,
        retriever: BaseRetriever,
        *,
        weight: float = 1.0,
        timeout: float = 15.0,
    ) -> "CompositeRetriever":
        """Register a sub-retriever.

        Args:
            name: Human-readable name (for logging).
            retriever: Any ``BaseRetriever`` implementation.
            weight: Base score multiplier (1.0 = normal, >1 = preferred).
            timeout: Per-source timeout in seconds.

        Returns:
            self, for fluent chaining.
        """
        self._entries.append(
            _RetrieverEntry(name=name, retriever=retriever, weight=weight, timeout=timeout)
        )
        logger.debug("Registered retriever '%s' (weight=%.2f)", name, weight)
        return self

    @property
    def source_count(self) -> int:
        return len(self._entries)

    # ── BaseRetriever interface ──────────────────────────────────────
    async def retrieve(self, query: str, k: int = 15) -> List[str]:
        """Retrieve from all sources concurrently, score, rank, return top-k."""
        if not self._entries:
            logger.warning("CompositeRetriever has no sub-retrievers.")
            return []

        # Fan-out to all sources concurrently
        tasks = [
            self._retrieve_from(entry, query, k)
            for entry in self._entries
        ]
        results: List[List[ScoredEvidence]] = await asyncio.gather(*tasks)

        # Flatten
        all_evidence: List[ScoredEvidence] = []
        for batch in results:
            all_evidence.extend(batch)

        if not all_evidence:
            return []

        # Deduplicate
        deduped = self._deduplicate(all_evidence)

        # Sort by score descending
        deduped.sort(key=lambda e: e.score, reverse=True)

        logger.info(
            "Composite retriever: %d raw → %d deduped → returning top %d",
            len(all_evidence), len(deduped), min(k, len(deduped)),
        )

        return [e.text for e in deduped[:k]]

    async def retrieve_scored(self, query: str, k: int = 15) -> List[ScoredEvidence]:
        """Like ``retrieve()``, but returns ``ScoredEvidence`` objects
        with scores and source attribution — useful for auditing.
        """
        if not self._entries:
            return []

        tasks = [self._retrieve_from(entry, query, k) for entry in self._entries]
        results = await asyncio.gather(*tasks)

        all_evidence: List[ScoredEvidence] = []
        for batch in results:
            all_evidence.extend(batch)

        deduped = self._deduplicate(all_evidence)
        deduped.sort(key=lambda e: e.score, reverse=True)
        return deduped[:k]

    # ── Internal ─────────────────────────────────────────────────────
    async def _retrieve_from(
        self, entry: _RetrieverEntry, query: str, k: int
    ) -> List[ScoredEvidence]:
        """Retrieve from a single source with timeout and scoring."""
        try:
            raw: List[str] = await asyncio.wait_for(
                entry.retriever.retrieve(query, k),
                timeout=entry.timeout,
            )
        except asyncio.TimeoutError:
            logger.warning("Retriever '%s' timed out after %.1fs", entry.name, entry.timeout)
            return []
        except Exception as exc:
            logger.warning("Retriever '%s' failed: %s", entry.name, exc)
            return []

        scored = []
        for snippet in raw:
            score = self._score_evidence(snippet, entry.weight)
            etype = self._classify_evidence(snippet)
            scored.append(
                ScoredEvidence(
                    text=snippet,
                    score=score,
                    source=entry.name,
                    evidence_type=etype,
                )
            )

        logger.debug("'%s' returned %d evidence items.", entry.name, len(scored))
        return scored

    @staticmethod
    def _score_evidence(text: str, base_weight: float) -> float:
        """Heuristic scoring based on content analysis.

        Scoring factors:
        1. Base weight from the source registration
        2. Severity keywords boost
        3. Evidence level boost (if tagged)
        4. Length normalization (prefer substantive over trivial)
        """
        score = base_weight

        text_upper = text.upper()

        # Severity boost
        if "CONTRAINDICATED" in text_upper:
            score += 0.5
        elif "SEVERE" in text_upper:
            score += 0.4
        elif "MODERATE" in text_upper:
            score += 0.2
        elif "MINOR" in text_upper:
            score += 0.1

        # Evidence level boost
        if "EVIDENCE: A" in text_upper or "EVIDENCE_LEVEL: A" in text_upper:
            score += 0.3
        elif "EVIDENCE: B" in text_upper:
            score += 0.15

        # Source reliability boost
        if "FDA" in text_upper:
            score += 0.25
        elif "DRUGBANK" in text_upper or "AIIMS" in text_upper:
            score += 0.15

        # Structured finding indicator (from graph retriever)
        if text.startswith("["):
            score += 0.1  # Graph evidence is structured

        # Length normalization — very short evidence is less useful
        if len(text) < 50:
            score *= 0.7
        elif len(text) > 200:
            score *= 1.1  # Slightly prefer detailed evidence

        return round(score, 3)

    @staticmethod
    def _classify_evidence(text: str) -> str:
        """Classify evidence type from its text content."""
        text_upper = text.upper()
        if "DRUG INTERACTION" in text_upper:
            return "drug_interaction"
        if "CONTRAINDICATION" in text_upper:
            return "contraindication"
        if "CYP450" in text_upper or "METABOLI" in text_upper:
            return "cyp450_conflict"
        if "ALLERGY" in text_upper:
            return "allergy"
        if "DOSE ADJUSTMENT" in text_upper or "DOSAGE" in text_upper:
            return "dosage_adjustment"
        if "GUIDELINE" in text_upper or "PROTOCOL" in text_upper:
            return "guideline"
        return "general"

    def _deduplicate(
        self, evidence: List[ScoredEvidence]
    ) -> List[ScoredEvidence]:
        """Remove near-duplicate evidence, keeping the higher-scored version.

        Uses a simple token-overlap ratio for deduplication.
        """
        if not evidence:
            return []

        kept: List[ScoredEvidence] = []
        for candidate in sorted(evidence, key=lambda e: e.score, reverse=True):
            is_dup = False
            for existing in kept:
                if self._similarity(candidate.text, existing.text) >= self._dedup_threshold:
                    is_dup = True
                    break
            if not is_dup:
                kept.append(candidate)
        return kept

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        """Token-overlap similarity (Jaccard index)."""
        tokens_a = set(a.lower().split())
        tokens_b = set(b.lower().split())
        if not tokens_a or not tokens_b:
            return 0.0
        intersection = tokens_a & tokens_b
        union = tokens_a | tokens_b
        return len(intersection) / len(union)
