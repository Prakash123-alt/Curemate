"""
CureMate RAT — Core Engine (v2)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Implements the **Retrieval-Augmented Thinking** loop:

    ┌─────────┐    ┌──────────┐    ┌──────────┐
    │  THINK  │───▶│ RETRIEVE │───▶│  REVISE  │──┐
    └─────────┘    └──────────┘    └──────────┘  │
         ▲                                        │
         └────────────────────────────────────────┘
                   (repeat until confident)
                          │
                          ▼
                   ┌────────────┐
                   │   ASSESS   │
                   └────────────┘

v2 enhancements:
  • Supports **multiple retrievers** via ``CompositeRetriever``
  • **Evidence scoring & ranking** — high-severity findings surface first
  • **Evidence citations** — full audit trail of what informed the assessment
  • **Drug safety findings** — structured extraction from graph evidence
  • **Retry with exponential backoff** on provider failures
  • **Medical-aware prompt assembly** — injects drug-safety evidence separately
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from typing import Dict, List, Optional

from curemate_rat._logging import get_logger, new_correlation_id
from curemate_rat.config import RATConfig
from curemate_rat.exceptions import (
    RATError,
    RATProviderError,
    RATRetrieverError,
)
from curemate_rat.models import (
    DrugSafetyFinding,
    EvidenceCitation,
    FinalAssessment,
    RATResult,
    ThinkStep,
)
from curemate_rat.providers.base import BaseLLMProvider
from curemate_rat.providers.deepseek import DeepSeekProvider
from curemate_rat.providers.mock import MockProvider
from curemate_rat.retrievers.base import BaseRetriever

logger = get_logger(__name__)

# Severity tags from the graph retriever that indicate structured findings
_SAFETY_PREFIXES = {
    "[DRUG INTERACTION": "drug_interaction",
    "[CONTRAINDICATION": "contraindication",
    "[CYP450 CONFLICT": "cyp450_conflict",
    "[ALLERGY": "allergy",
    "[DOSE ADJUSTMENT": "dosage_adjustment",
}


class RATEngine:
    """Stateless, async engine that executes a single RAT session per ``run()`` call.

    v2 supports composite retrieval, evidence scoring, and retry logic.

    Usage::

        from curemate_rat import RATEngine, RATConfig
        from curemate_rat.retrievers.composite import CompositeRetriever
        from curemate_rat.retrievers.neo4j_medical import Neo4jMedicalRetriever

        config = RATConfig.from_env()
        composite = CompositeRetriever()
        composite.add("neo4j_kg", Neo4jMedicalRetriever.from_env(), weight=1.0)

        engine = RATEngine(config, retriever=composite)
        result = await engine.run("Patient 55M with T2DM, prescribed Metformin + Enalapril")
    """

    def __init__(
        self,
        config: RATConfig,
        *,
        retriever: Optional[BaseRetriever] = None,
        provider: Optional[BaseLLMProvider] = None,
    ) -> None:
        self._cfg = config
        self._retriever = retriever
        self._provider = provider or self._build_provider(config)

    # ── Public API ───────────────────────────────────────────────────────
    async def run(self, context: str) -> RATResult:
        """Execute a full RAT session with evidence scoring and audit trail.

        Args:
            context: Seed text — the clinical (or domain-specific) data to reason about.

        Returns:
            ``RATResult`` containing the final assessment, think-step log,
            scored evidence, drug safety findings, and correlation ID.
        """
        cid = new_correlation_id()
        t0 = time.perf_counter()
        logger.info("Starting RAT session  (max_iter=%d, threshold=%.2f)",
                     self._cfg.max_iterations, self._cfg.confidence_threshold)

        think_steps: List[ThinkStep] = []
        queries_made: List[str] = []
        evidence: List[str] = []
        evidence_citations: List[EvidenceCitation] = []
        drug_safety_findings: List[DrugSafetyFinding] = []
        evidence_sources: Counter = Counter()
        accumulated_evidence = ""

        # ── iterative think → retrieve → revise ────────────────────────
        for i in range(1, self._cfg.max_iterations + 1):
            logger.info("── Iteration %d/%d ──", i, self._cfg.max_iterations)

            # 1. THINK
            user_msg = self._build_think_prompt(context, accumulated_evidence, i)
            step = await self._safe_think(user_msg, iteration=i)
            think_steps.append(step)

            logger.info(
                "Think → confidence=%.2f  query=%s",
                step.confidence,
                (step.retrieval_query or "(none)")[:80],
            )

            # 2. Check early exit
            if step.confidence >= self._cfg.confidence_threshold:
                logger.info("Confidence threshold met — skipping further retrieval.")
                break

            # 3. RETRIEVE
            if step.retrieval_query and self._retriever:
                snippets = await self._safe_retrieve(step.retrieval_query)
                if snippets:
                    queries_made.append(step.retrieval_query)
                    evidence.extend(snippets)

                    # Track evidence citations from composite retriever
                    scored_evidence = await self._get_scored_evidence(step.retrieval_query)
                    for se in scored_evidence:
                        evidence_citations.append(
                            EvidenceCitation(
                                text=se.text,
                                source=se.source,
                                score=se.score,
                                evidence_type=se.evidence_type,
                            )
                        )
                        evidence_sources[se.source] += 1

                    # Extract structured drug safety findings
                    for snippet in snippets:
                        finding = self._parse_safety_finding(snippet)
                        if finding:
                            drug_safety_findings.append(finding)

                    # Build evidence section for next iteration
                    # Separate safety-critical from general evidence
                    safety_evidence = [s for s in snippets if s.startswith("[")]
                    general_evidence = [s for s in snippets if not s.startswith("[")]

                    evidence_block = f"\n\n--- Evidence (iter {i}) ---\n"
                    if safety_evidence:
                        evidence_block += "DRUG SAFETY FINDINGS:\n" + "\n".join(safety_evidence)
                    if general_evidence:
                        evidence_block += "\nGUIDELINE EVIDENCE:\n" + "\n".join(general_evidence)
                    accumulated_evidence += evidence_block

                    # Update the think step with evidence used
                    step.evidence_used = snippets[:5]  # Top 5 for audit

        # ── final assessment ────────────────────────────────────────────
        assessment = await self._safe_assess(
            context, accumulated_evidence, drug_safety_findings
        )

        # Attach evidence citations and safety findings to the assessment
        assessment.evidence_citations = evidence_citations
        assessment.drug_safety_findings = drug_safety_findings

        duration = round(time.perf_counter() - t0, 3)

        # Build severity summary
        severity_summary: Dict[str, int] = Counter()
        for f in drug_safety_findings:
            severity_summary[f.severity] += 1

        logger.info(
            "RAT session complete  iterations=%d  duration=%.2fs  confidence=%.2f  "
            "safety_findings=%d  evidence_sources=%s",
            len(think_steps), duration, assessment.confidence,
            len(drug_safety_findings), dict(evidence_sources),
        )

        return RATResult(
            assessment=assessment,
            think_steps=think_steps,
            total_iterations=len(think_steps),
            queries_made=queries_made,
            evidence_collected=evidence,
            duration_seconds=duration,
            provider_used=self._provider.name,
            correlation_id=cid,
            evidence_sources=dict(evidence_sources),
            drug_safety_summary=dict(severity_summary),
        )

    # ── Scored evidence retrieval ────────────────────────────────────────
    async def _get_scored_evidence(self, query: str) -> list:
        """If the retriever is a CompositeRetriever, get scored evidence.
        Otherwise return empty list.
        """
        try:
            from curemate_rat.retrievers.composite import CompositeRetriever, ScoredEvidence
            if isinstance(self._retriever, CompositeRetriever):
                return await self._retriever.retrieve_scored(query)
        except ImportError:
            pass
        return []

    # ── Drug safety finding extraction ───────────────────────────────────
    @staticmethod
    def _parse_safety_finding(snippet: str) -> Optional[DrugSafetyFinding]:
        """Parse a structured evidence snippet from the Neo4j retriever
        into a DrugSafetyFinding model.

        E.g.: "[DRUG INTERACTION — SEVERE] Aspirin + Warfarin: bleeding risk..."
        """
        for prefix, finding_type in _SAFETY_PREFIXES.items():
            if snippet.startswith(prefix):
                try:
                    # Parse severity from the tag
                    severity = "moderate"  # default
                    for sev in ("contraindicated", "severe", "moderate", "minor"):
                        if sev.upper() in snippet.upper().split("]")[0]:
                            severity = sev
                            break

                    # Parse drug names
                    content = snippet.split("]", 1)[1].strip() if "]" in snippet else snippet
                    drug1, drug2 = "", None

                    if "+" in content.split(":")[0]:
                        parts = content.split(":")[0].split("+")
                        drug1 = parts[0].strip()
                        drug2 = parts[1].strip() if len(parts) > 1 else None
                    elif content:
                        drug1 = content.split(":")[0].strip()

                    # Extract recommendation
                    rec = ""
                    if "Recommendation:" in snippet:
                        rec = snippet.split("Recommendation:", 1)[1].strip()
                        if "(" in rec:
                            rec = rec[:rec.rindex("(")].strip()

                    # Extract mechanism
                    mech = None
                    if "Mechanism:" in snippet:
                        mech = snippet.split("Mechanism:", 1)[1].split(".")[0].strip()

                    return DrugSafetyFinding(
                        finding_type=finding_type,
                        drug1=drug1 or "unknown",
                        drug2=drug2,
                        severity=severity,
                        detail=content.split(".", 1)[0] if content else snippet,
                        mechanism=mech,
                        recommendation=rec,
                        source="neo4j_knowledge_graph",
                    )
                except Exception:
                    pass
        return None

    # ── Prompt assembly ──────────────────────────────────────────────────
    def _build_think_prompt(
        self, context: str, evidence: str, iteration: int
    ) -> str:
        parts = [f"CLINICAL CONTEXT:\n{context}"]
        if evidence:
            parts.append(f"EVIDENCE GATHERED SO FAR:\n{evidence}")
        parts.append(f"This is iteration {iteration} of {self._cfg.max_iterations}.")
        return "\n\n".join(parts)

    def _build_assess_prompt(
        self, context: str, evidence: str,
        safety_findings: List[DrugSafetyFinding] | None = None,
    ) -> str:
        parts = [f"CLINICAL CONTEXT:\n{context}"]
        if evidence:
            parts.append(f"ALL EVIDENCE GATHERED:\n{evidence}")

        # Inject structured safety findings for the LLM
        if safety_findings:
            safety_section = "\n".join(
                f"  • [{f.severity.upper()}] {f.finding_type}: {f.drug1}"
                + (f" + {f.drug2}" if f.drug2 else "")
                + f": {f.detail}"
                + (f" → {f.recommendation}" if f.recommendation else "")
                for f in safety_findings
            )
            parts.append(
                f"STRUCTURED DRUG SAFETY FINDINGS ({len(safety_findings)} total):\n"
                + safety_section
            )

        parts.append(
            "LIABILITY RULE: You are informing the patient of the standard of care, not independently diagnosing. "
            "If the retrieved evidence contains a standard treatment protocol for the matched differential diagnosis, "
            "YOU MUST DETAIL IT EXACTLY in the final assessment summary and triage instructions. "
            "Include duration, frequency, and medicine name. "
            "Do not use vague medical disclaimers if clear guideline protocols are available; instead, use explicit Red Flag conditions to handle risk."
        )
        parts.append("Produce your FINAL clinical assessment now.")
        return "\n\n".join(parts)

    # ── Fault-tolerant wrappers with retry ───────────────────────────────
    async def _safe_think(self, user_msg: str, *, iteration: int) -> ThinkStep:
        """Call the provider with retry; on failure return a low-confidence fallback."""
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._cfg.max_retries + 1):
            try:
                return await self._provider.think(
                    system_prompt=self._cfg.think_system_prompt,
                    user_message=user_msg,
                    iteration=iteration,
                    timeout=self._cfg.think_timeout,
                )
            except RATError as exc:
                last_exc = exc
                if attempt < self._cfg.max_retries:
                    delay = 2 ** (attempt - 1)  # Exponential backoff: 1s, 2s, 4s
                    logger.warning(
                        "Think step %d attempt %d/%d failed: %s — retrying in %ds",
                        iteration, attempt, self._cfg.max_retries, exc, delay,
                    )
                    await asyncio.sleep(delay)

        logger.warning("Think step %d failed after %d attempts: %s — injecting fallback.",
                        iteration, self._cfg.max_retries, last_exc)
        return ThinkStep(
            iteration=iteration,
            partial_reasoning=f"[Fallback] Provider error: {last_exc}",
            knowledge_gaps=[],
            retrieval_query=None,
            confidence=0.0,
        )

    async def _safe_retrieve(self, query: str) -> List[str]:
        """Call the retriever; on failure return empty list."""
        try:
            return await self._retriever.retrieve(query)  # type: ignore[union-attr]
        except Exception as exc:
            logger.warning("Retrieval failed for '%s': %s", query[:60], exc)
            return []

    async def _safe_assess(
        self, context: str, evidence: str,
        safety_findings: List[DrugSafetyFinding] | None = None,
    ) -> FinalAssessment:
        """Call the provider with retry; on failure return a conservative fallback."""
        user_msg = self._build_assess_prompt(context, evidence, safety_findings)
        last_exc: Optional[Exception] = None
        for attempt in range(1, self._cfg.max_retries + 1):
            try:
                return await self._provider.assess(
                    system_prompt=self._cfg.assess_system_prompt,
                    user_message=user_msg,
                    timeout=self._cfg.assess_timeout,
                )
            except RATError as exc:
                last_exc = exc
                if attempt < self._cfg.max_retries:
                    delay = 2 ** (attempt - 1)
                    logger.warning(
                        "Assessment attempt %d/%d failed: %s — retrying in %ds",
                        attempt, self._cfg.max_retries, exc, delay,
                    )
                    await asyncio.sleep(delay)

        logger.error("Final assessment failed after %d attempts: %s — returning safe fallback.",
                      self._cfg.max_retries, last_exc)
        return FinalAssessment(
            risks_identified=["Assessment engine encountered an error — manual review required."],
            assessment_summary=f"RAT engine error: {last_exc}. Manual clinical review is strongly recommended.",
            triage_instructions="Consult a clinician directly.",
            red_flags=[],
            needs_human_review=True,
            confidence=0.0,
        )

    # ── Provider factory ─────────────────────────────────────────────────
    @staticmethod
    def _build_provider(config: RATConfig) -> BaseLLMProvider:
        if config.provider == "mock":
            return MockProvider()
        if config.provider in ("deepseek", "openai"):
            if not config.api_key:
                logger.warning("No API key — falling back to MockProvider.")
                return MockProvider()
            return DeepSeekProvider(
                api_key=config.api_key,
                base_url=config.base_url,
                model=config.model,
                temperature=config.temperature,
            )
        raise RATProviderError(f"Unknown provider: {config.provider!r}")
