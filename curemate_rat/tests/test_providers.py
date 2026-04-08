"""Tests for LLM providers."""

from __future__ import annotations

import pytest

from curemate_rat.models import FinalAssessment, ThinkStep
from curemate_rat.providers.mock import MockProvider


@pytest.mark.asyncio
class TestMockProvider:
    async def test_think_returns_step(self):
        p = MockProvider()
        step = await p.think("sys", "user msg", iteration=1, timeout=5.0)
        assert isinstance(step, ThinkStep)
        assert step.iteration == 1
        assert step.confidence > 0

    async def test_think_confidence_increases(self):
        p = MockProvider()
        s1 = await p.think("sys", "user", iteration=1, timeout=5.0)
        s2 = await p.think("sys", "user", iteration=2, timeout=5.0)
        assert s2.confidence >= s1.confidence

    async def test_assess_returns_assessment(self):
        p = MockProvider()
        a = await p.assess("sys", "user msg", timeout=5.0)
        assert isinstance(a, FinalAssessment)
        assert a.assessment_summary != ""
        assert a.confidence > 0

    async def test_provider_name(self):
        assert MockProvider().name == "mock"
