"""Integration tests for the RAT engine (mock provider, no network)."""

from __future__ import annotations

import pytest
import pytest_asyncio  # noqa: F401  (ensures the async plugin is loaded)

from curemate_rat.config import RATConfig
from curemate_rat.engine import RATEngine
from curemate_rat.models import RATResult


SAMPLE_CONTEXT = """\
PATIENT HISTORY:
  Age: 55, Gender: Male
  BMI: 26.0
  Conditions: Type 2 Diabetes Mellitus (T2DM), Hypertension (HTN)
  Allergies: Penicillin
  Current Meds: Metformin 500 mg, Amlodipine 5 mg

CURRENT PRESCRIPTION:
  Symptoms: Cough, Fever
  Medicines: Asthalin (100mg, 1-0-1)
"""


@pytest.mark.asyncio
class TestRATEngineWithMock:
    """All tests use the mock provider — no API key needed."""

    async def test_basic_run(self, mock_config: RATConfig, dummy_retriever):
        engine = RATEngine(mock_config, retriever=dummy_retriever)
        result = await engine.run(SAMPLE_CONTEXT)

        assert isinstance(result, RATResult)
        assert result.total_iterations >= 1
        assert result.provider_used == "mock"
        assert result.assessment.confidence > 0

    async def test_runs_without_retriever(self, mock_config: RATConfig):
        engine = RATEngine(mock_config, retriever=None)
        result = await engine.run(SAMPLE_CONTEXT)

        assert isinstance(result, RATResult)
        assert result.queries_made == []  # no retriever → no queries

    async def test_evidence_collected(self, dummy_retriever):
        # Use a high threshold so the mock (0.70 on iter 1) doesn't exit early
        cfg = RATConfig(provider="mock", max_iterations=3, confidence_threshold=0.85)
        engine = RATEngine(cfg, retriever=dummy_retriever)
        result = await engine.run(SAMPLE_CONTEXT)

        # Mock provider asks for retrieval in early iterations
        assert len(result.evidence_collected) >= 1

    async def test_correlation_id_set(self, mock_config: RATConfig):
        engine = RATEngine(mock_config)
        result = await engine.run(SAMPLE_CONTEXT)

        assert result.correlation_id != ""
        assert len(result.correlation_id) == 12

    async def test_duration_non_negative(self, mock_config: RATConfig):
        engine = RATEngine(mock_config)
        result = await engine.run(SAMPLE_CONTEXT)

        assert result.duration_seconds >= 0

    async def test_assessment_has_summary(self, mock_config: RATConfig):
        engine = RATEngine(mock_config)
        result = await engine.run(SAMPLE_CONTEXT)

        assert result.assessment.assessment_summary != ""
        assert isinstance(result.assessment.risks_identified, list)

    async def test_think_steps_recorded(self, mock_config: RATConfig, dummy_retriever):
        engine = RATEngine(mock_config, retriever=dummy_retriever)
        result = await engine.run(SAMPLE_CONTEXT)

        assert len(result.think_steps) >= 1
        for step in result.think_steps:
            assert step.iteration >= 1
            assert 0.0 <= step.confidence <= 1.0


@pytest.mark.asyncio
class TestRATEngineConfig:
    async def test_single_iteration(self, dummy_retriever):
        cfg = RATConfig(provider="mock", max_iterations=1, confidence_threshold=0.0)
        engine = RATEngine(cfg, retriever=dummy_retriever)
        result = await engine.run(SAMPLE_CONTEXT)

        assert result.total_iterations == 1

    async def test_high_confidence_exits_early(self):
        """Mock provider confidence ramps up — with threshold=0.5 it should exit early."""
        cfg = RATConfig(provider="mock", max_iterations=5, confidence_threshold=0.50)
        engine = RATEngine(cfg)
        result = await engine.run(SAMPLE_CONTEXT)

        # With threshold 0.50 and mock starting at 0.70, should exit on iteration 1
        assert result.total_iterations <= 2
