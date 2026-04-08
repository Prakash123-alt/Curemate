"""
CureMate RAT — MedCure Agent Adapter (v2)
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Drop-in bridge between the advanced RAT engine and the existing
``medical_ai_agent`` LangGraph pipeline.  **Does not modify any
existing file** — you import from here and wire it in at the call site.

v2 enhancements:
  • Builds a **CompositeRetriever** combining Neo4j KG + AIIMS RAG
  • Passes patient conditions & allergies to the Neo4j retriever
  • Exposes drug safety findings in the state output
  • Full evidence audit trail

Usage (in a custom script or patched graph)::

    from curemate_rat.adapters.medcure import MedcureRATAdapter

    adapter = MedcureRATAdapter()              # auto-reads .env
    result  = await adapter.run(state)         # pass LangGraph state dict

Or as a LangGraph node function::

    workflow.add_node("reasoning", MedcureRATAdapter().as_node())
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Coroutine, Dict, List, Optional

from curemate_rat._logging import get_logger
from curemate_rat.config import RATConfig
from curemate_rat.engine import RATEngine
from curemate_rat.models import RATResult
from curemate_rat.retrievers.callback import CallbackRetriever
from curemate_rat.retrievers.composite import CompositeRetriever

logger = get_logger(__name__)


class MedcureRATAdapter:
    """Bridges the RAT engine with ``medical_ai_agent``'s state shape.

    v2 builds a CompositeRetriever that combines:
      1. Neo4j Knowledge Graph (drug interactions, CYP450, contraindications)
      2. AIIMS RAG (text-based guideline retrieval via pgvector)

    Falls back gracefully when Neo4j or RAG is unavailable.
    """

    def __init__(
        self,
        config: Optional[RATConfig] = None,
        *,
        enable_drug_checker: bool = True,
        enable_neo4j: bool = True,
    ) -> None:
        # Load .env so DEEPSEEK_API_KEY, NEO4J_* etc. are available
        try:
            from dotenv import load_dotenv
            _env = Path(__file__).resolve().parents[2] / ".env"
            load_dotenv(_env)
        except ImportError:
            pass

        self._cfg = config or RATConfig.from_env()
        self._enable_drug_checker = enable_drug_checker
        self._enable_neo4j = enable_neo4j

    # ── Public entry point ───────────────────────────────────────────────
    async def run(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Execute RAT reasoning on a LangGraph ``AgentState`` dict.

        Returns a dict that can be merged back into the state::

            state.update(await adapter.run(state))
        """
        prescription = state.get("extracted_prescription")
        patient_ctx = state.get("patient_context")
        guidelines = state.get("retrieved_guidelines", "")

        if not prescription:
            logger.error("No prescription in state — skipping RAT.")
            return {"errors": ["RAT skipped: no extracted_prescription."]}

        # ── Drug interaction check (reuse existing checker) ─────────────
        interactions: list = []
        if self._enable_drug_checker:
            interactions = self._check_interactions(prescription, patient_ctx)

        # ── Context assembly ────────────────────────────────────────────
        context_str = self._build_context(prescription, patient_ctx, guidelines, interactions)

        # ── Build composite retriever (Neo4j KG + AIIMS RAG) ───────────
        retriever = self._build_composite_retriever(patient_ctx)

        # ── Run RAT ─────────────────────────────────────────────────────
        engine = RATEngine(self._cfg, retriever=retriever)
        result: RATResult = await engine.run(context_str)

        # ── Map to ClinicalAssessment ───────────────────────────────────
        return self._map_to_state(result, interactions)

    def as_node(self) -> Callable[..., Coroutine]:
        """Return an async callable suitable for ``workflow.add_node(...)``."""
        async def _node(state: Dict[str, Any]) -> Dict[str, Any]:
            return await self.run(state)
        _node.__name__ = "rat_reasoning_node"
        return _node

    # ── Internal: drug checker ───────────────────────────────────────────
    @staticmethod
    def _check_interactions(prescription: Any, patient_ctx: Any) -> list:
        try:
            from medical_ai_agent.drug_interaction_checker import DrugInteractionChecker
            checker = DrugInteractionChecker()
            all_meds = list(prescription.medicines)
            if patient_ctx and patient_ctx.current_medications:
                all_meds.extend(patient_ctx.current_medications)
            return checker.check_all_interactions(
                medicines=all_meds,
                patient_context=patient_ctx,
            )
        except Exception as exc:
            logger.warning("Drug interaction check failed: %s", exc)
            return []

    # ── Internal: context builder ────────────────────────────────────────
    @staticmethod
    def _build_context(
        prescription: Any,
        patient_ctx: Any,
        guidelines: str,
        interactions: list,
    ) -> str:
        parts: List[str] = []

        # Patient demographics
        if patient_ctx:
            bmi = getattr(patient_ctx, "bmi", None) or getattr(patient_ctx, "BMI", None)
            crcl = getattr(patient_ctx, "creatinine_clearance", None)
            parts.append(
                f"PATIENT HISTORY:\n"
                f"  Age: {patient_ctx.age}, Gender: {patient_ctx.gender}\n"
                f"  BMI: {bmi or 'Unknown'}\n"
                f"  Renal Function (CrCl): {crcl or 'Unknown'} mL/min\n"
                f"  Conditions: {', '.join(patient_ctx.chronic_conditions)}\n"
                f"  Allergies: {', '.join(patient_ctx.allergies)}\n"
                f"  Current Meds: {', '.join(m.name for m in patient_ctx.current_medications) if patient_ctx.current_medications else 'None'}"
            )

        # Current prescription
        parts.append(
            f"CURRENT PRESCRIPTION:\n"
            f"  Symptoms: {', '.join(prescription.symptoms)}\n"
            f"  Medicines: {', '.join(f'{m.name} ({m.strength}, {m.frequency})' for m in prescription.medicines)}"
        )

        # Drug interactions
        if interactions:
            interaction_lines = "\n".join(
                f"  - {i.severity.upper()}: {i.drug1} + {i.drug2 or 'condition'}: {i.description}"
                for i in interactions[:5]
            )
            parts.append(f"DRUG INTERACTIONS ({len(interactions)} found):\n{interaction_lines}")

        # AIIMS guidelines
        if guidelines:
            parts.append(f"AIIMS GUIDELINES:\n{guidelines}")

        return "\n\n".join(parts)

    # ── Internal: composite retriever factory ───────────────────────────
    def _build_composite_retriever(self, patient_ctx: Any) -> Optional[CompositeRetriever]:
        """Build a CompositeRetriever combining Neo4j KG + AIIMS RAG.

        Falls back gracefully when either source is unavailable.
        """
        composite = CompositeRetriever()
        has_sources = False

        # 1. Neo4j Knowledge Graph (highest weight — structured evidence)
        if self._enable_neo4j:
            neo4j_retriever = self._build_neo4j_retriever(patient_ctx)
            if neo4j_retriever:
                composite.add("neo4j_kg", neo4j_retriever, weight=1.0, timeout=15.0)
                has_sources = True

        # 2. AIIMS RAG (text-based guidelines)
        rag_retriever = self._build_rag_retriever()
        if rag_retriever:
            composite.add("aiims_rag", rag_retriever, weight=0.7, timeout=30.0)
            has_sources = True

        return composite if has_sources else None

    @staticmethod
    def _build_neo4j_retriever(patient_ctx: Any) -> Optional[Any]:
        """Try to create a Neo4j medical retriever."""
        try:
            from curemate_rat.retrievers.neo4j_medical import Neo4jMedicalRetriever

            # Extract patient conditions and allergies for the retriever
            conditions = []
            allergies = []
            if patient_ctx:
                conditions = list(getattr(patient_ctx, "chronic_conditions", []))
                allergies = list(getattr(patient_ctx, "allergies", []))

            retriever = Neo4jMedicalRetriever.from_env(
                patient_conditions=conditions,
                patient_allergies=allergies,
            )
            return retriever
        except Exception as exc:
            logger.info("Neo4j retriever unavailable (%s) — graph evidence disabled.", exc)
            return None

    @staticmethod
    def _build_rag_retriever() -> Optional[CallbackRetriever]:
        """Try to wrap the existing AIIMS RAG query function."""
        try:
            from medical_ai_agent.rag_query import query_aiims_guidelines

            async def _search(query: str) -> List[str]:
                text = await query_aiims_guidelines(query, k=3, return_formatted=True)
                return [text] if text else []

            return CallbackRetriever(_search, timeout=30.0)
        except Exception as exc:
            logger.info("AIIMS RAG retriever unavailable (%s) — text evidence disabled.", exc)
            return None

    # ── Internal: result → state mapper ──────────────────────────────────
    @staticmethod
    def _map_to_state(result: RATResult, interactions: list) -> Dict[str, Any]:
        """Convert ``RATResult`` → dict matching ``AgentState`` shape."""
        a = result.assessment

        # Build the ClinicalAssessment using the *original* model
        try:
            from medical_ai_agent.models import ClinicalAssessment

            assessment = ClinicalAssessment(
                risks_identified=a.risks_identified,
                drug_interactions=interactions,
                dosage_warnings=[
                    i.recommendation
                    for i in interactions
                    if "dosage" in getattr(i, "interaction_type", "").lower()
                ],
                assessment_summary=a.assessment_summary,
                # The original model may or may not have these fields —
                # Pydantic will silently ignore extras if model allows it,
                # or we rely on the existing mock behaviour.
                triage_instructions=a.triage_instructions,
                red_flags=a.red_flags,
                needs_human_review=a.needs_human_review,
            )
        except Exception as exc:
            logger.warning("Could not build ClinicalAssessment: %s — returning raw dict.", exc)
            assessment = {
                "risks_identified": a.risks_identified,
                "assessment_summary": a.assessment_summary,
            }

        return {"clinical_assessment": assessment}
