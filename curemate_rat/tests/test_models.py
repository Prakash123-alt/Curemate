"""Unit tests for Pydantic models."""

from __future__ import annotations

import pytest

from curemate_rat.models import FinalAssessment, RATResult, ThinkStep


class TestThinkStep:
    def test_valid_step(self):
        step = ThinkStep(
            iteration=1,
            partial_reasoning="Checking drug interactions.",
            knowledge_gaps=["renal dosing"],
            retrieval_query="AIIMS renal dosing guidelines",
            confidence=0.4,
        )
        assert step.iteration == 1
        assert step.confidence == 0.4

    def test_confidence_bounds(self):
        with pytest.raises(Exception):
            ThinkStep(iteration=1, partial_reasoning="x", confidence=-0.1)
        with pytest.raises(Exception):
            ThinkStep(iteration=1, partial_reasoning="x", confidence=1.5)

    def test_iteration_positive(self):
        with pytest.raises(Exception):
            ThinkStep(iteration=0, partial_reasoning="x", confidence=0.5)


class TestFinalAssessment:
    def test_defaults(self):
        a = FinalAssessment(
            assessment_summary="All clear.", confidence=0.9
        )
        assert a.risks_identified == []
        assert a.needs_human_review is False
        assert a.triage_instructions == ""

    def test_full_fields(self):
        a = FinalAssessment(
            risks_identified=["risk1"],
            assessment_summary="summary",
            triage_instructions="do X",
            red_flags=["sepsis"],
            needs_human_review=True,
            confidence=0.6,
        )
        assert a.red_flags == ["sepsis"]
        assert a.needs_human_review is True


class TestRATResult:
    def test_serialisation_roundtrip(self):
        result = RATResult(
            assessment=FinalAssessment(
                assessment_summary="ok", confidence=0.8
            ),
            total_iterations=2,
            duration_seconds=1.23,
            provider_used="mock",
        )
        data = result.model_dump()
        restored = RATResult(**data)
        assert restored.total_iterations == 2
        assert restored.provider_used == "mock"
