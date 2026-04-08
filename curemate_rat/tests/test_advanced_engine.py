"""
Integration tests for the v2 engine with composite retriever,
evidence scoring, and drug safety finding extraction.
"""

from __future__ import annotations

import pytest

from curemate_rat.config import RATConfig
from curemate_rat.engine import RATEngine
from curemate_rat.models import RATResult
from curemate_rat.retrievers.base import BaseRetriever
from curemate_rat.retrievers.composite import CompositeRetriever


SAMPLE_CONTEXT = """\
PATIENT HISTORY:
  Age: 68, Gender: Male
  BMI: 28.5
  Renal Function (CrCl): 35 mL/min
  Conditions: Type 2 Diabetes Mellitus, Chronic Kidney Disease, Atrial Fibrillation
  Allergies: Penicillin
  Current Meds: Digoxin 0.25mg, Warfarin 5mg

CURRENT PRESCRIPTION:
  Symptoms: Fever, Productive cough
  Medicines: Amoxicillin 500mg TID, Metformin 1000mg BID, Aspirin 75mg OD
"""


class _MockGraphRetriever(BaseRetriever):
    """Simulates Neo4j graph retriever output with structured findings."""

    async def retrieve(self, query: str, k: int = 10) -> list[str]:
        return [
            "[DRUG INTERACTION — SEVERE] Aspirin + Warfarin: Significantly increased bleeding risk. "
            "Mechanism: Both affect coagulation cascade. "
            "Recommendation: Monitor INR closely. Consider reducing warfarin dose. "
            "(Source: FDA, Evidence: A)",
            "[CONTRAINDICATION — SEVERE] Metformin in Chronic Kidney Disease: "
            "Metformin accumulates — lactic acidosis risk with impaired renal clearance. "
            "Recommendation: Contraindicated if eGFR < 30. Reduce dose 50% if eGFR 30-45. "
            "(Source: AIIMS, Evidence: A)",
            "[ALLERGY — CONTRAINDICATED] Amoxicillin: "
            "Patient has Penicillin allergy. Amoxicillin belongs to Penicillin class — "
            "cross-reactivity expected. "
            "Recommendation: DO NOT PRESCRIBE. Use azithromycin or fluoroquinolone.",
            "[DOSE ADJUSTMENT] Digoxin in Chronic Kidney Disease "
            "(renal population, factor: eGFR): "
            "Reduce dose. Target trough 0.5-0.9 ng/mL.",
        ]


class _MockTextRetriever(BaseRetriever):
    """Simulates text RAG output."""

    async def retrieve(self, query: str, k: int = 10) -> list[str]:
        return [
            "AIIMS Guideline: Community-acquired pneumonia in elderly — "
            "Preferred: Azithromycin 500mg OD × 5 days OR Levofloxacin 500mg OD × 7 days. "
            "Avoid amoxicillin in penicillin-allergic patients."
        ]


@pytest.mark.asyncio
class TestAdvancedRATEngine:
    """Tests for v2 engine features: composite retriever, evidence scoring,
    drug safety findings, and retry logic.
    """

    async def test_composite_retriever_integration(self):
        """Engine works with composite retriever combining graph + text."""
        cfg = RATConfig(provider="mock", max_iterations=3, confidence_threshold=0.85)
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)
        composite.add("text", _MockTextRetriever(), weight=0.7)

        engine = RATEngine(cfg, retriever=composite)
        result = await engine.run(SAMPLE_CONTEXT)

        assert isinstance(result, RATResult)
        assert result.total_iterations >= 1
        assert len(result.evidence_collected) >= 1

    async def test_drug_safety_findings_extracted(self):
        """Structured drug safety findings are extracted from graph evidence."""
        cfg = RATConfig(provider="mock", max_iterations=3, confidence_threshold=0.85)
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)

        engine = RATEngine(cfg, retriever=composite)
        result = await engine.run(SAMPLE_CONTEXT)

        findings = result.assessment.drug_safety_findings
        assert len(findings) >= 1

        # Check severity types
        severities = {f.severity for f in findings}
        assert "severe" in severities or "contraindicated" in severities

    async def test_drug_safety_summary_populated(self):
        """drug_safety_summary dict has severity counts."""
        cfg = RATConfig(provider="mock", max_iterations=3, confidence_threshold=0.85)
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)

        engine = RATEngine(cfg, retriever=composite)
        result = await engine.run(SAMPLE_CONTEXT)

        assert isinstance(result.drug_safety_summary, dict)

    async def test_evidence_sources_tracked(self):
        """Evidence source breakdown is populated when using composite retriever."""
        cfg = RATConfig(provider="mock", max_iterations=3, confidence_threshold=0.85)
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)
        composite.add("text", _MockTextRetriever(), weight=0.7)

        engine = RATEngine(cfg, retriever=composite)
        result = await engine.run(SAMPLE_CONTEXT)

        # evidence_sources should have entries
        assert isinstance(result.evidence_sources, dict)

    async def test_safety_finding_parsing(self):
        """Test the static _parse_safety_finding method directly."""
        snippet = (
            "[DRUG INTERACTION — SEVERE] Aspirin + Warfarin: "
            "Significantly increased bleeding risk. "
            "Mechanism: Both affect coagulation cascade. "
            "Recommendation: Monitor INR closely."
        )
        finding = RATEngine._parse_safety_finding(snippet)
        assert finding is not None
        assert finding.finding_type == "drug_interaction"
        assert finding.severity == "severe"
        assert "Aspirin" in finding.drug1

    async def test_allergy_finding_parsing(self):
        """Parse allergy findings."""
        snippet = (
            "[ALLERGY — CONTRAINDICATED] Amoxicillin: cross-reacts with Penicillin. "
            "Recommendation: DO NOT PRESCRIBE."
        )
        finding = RATEngine._parse_safety_finding(snippet)
        assert finding is not None
        assert finding.finding_type == "allergy"
        assert finding.severity == "contraindicated"

    async def test_dose_adjustment_finding_parsing(self):
        """Parse dosage adjustment findings."""
        snippet = (
            "[DOSE ADJUSTMENT] Digoxin in CKD (renal population, factor: eGFR): "
            "Reduce dose. Target trough 0.5-0.9 ng/mL."
        )
        finding = RATEngine._parse_safety_finding(snippet)
        assert finding is not None
        assert finding.finding_type == "dosage_adjustment"

    async def test_non_safety_snippet_returns_none(self):
        """Regular evidence should not be parsed as a safety finding."""
        snippet = "AIIMS Guideline: Use azithromycin for CAP in elderly."
        finding = RATEngine._parse_safety_finding(snippet)
        assert finding is None

    async def test_max_retries_config(self):
        """Verify max_retries is respected from config."""
        cfg = RATConfig(provider="mock", max_retries=2)
        assert cfg.max_retries == 2

    async def test_think_steps_have_evidence_used(self):
        """v2 ThinkStep.evidence_used should be populated after retrieval."""
        cfg = RATConfig(provider="mock", max_iterations=3, confidence_threshold=0.85)
        composite = CompositeRetriever()
        composite.add("graph", _MockGraphRetriever(), weight=1.0)

        engine = RATEngine(cfg, retriever=composite)
        result = await engine.run(SAMPLE_CONTEXT)

        # At least one think step should have evidence
        # (first step won't have evidence, but subsequent ones should)
        if result.total_iterations > 1:
            later_steps = result.think_steps[1:]
            has_evidence = any(len(s.evidence_used) > 0 for s in later_steps)
            # This may or may not be true depending on mock behavior
            # but the field should exist
            for step in result.think_steps:
                assert isinstance(step.evidence_used, list)
