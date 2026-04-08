"""
CureMate RAT — Mock LLM Provider
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Deterministic, zero-latency provider for testing and development.
Produces realistic-looking outputs without any API call.
"""

from __future__ import annotations

from curemate_rat.models import FinalAssessment, ThinkStep
from curemate_rat.providers.base import BaseLLMProvider


class MockProvider(BaseLLMProvider):
    """Returns canned responses — perfect for CI and offline development."""

    @property
    def name(self) -> str:
        return "mock"

    async def think(
        self,
        system_prompt: str,
        user_message: str,
        *,
        iteration: int,
        timeout: float,
    ) -> ThinkStep:
        # Simulate gradually increasing confidence over iterations
        base_confidence = min(0.50 + iteration * 0.20, 0.95)

        queries = [
            "AIIMS protocol for drug interactions in elderly diabetic patients",
            "Renal dosage adjustment guidelines for common prescriptions",
            "Emergency red-flag criteria for polypharmacy patients",
        ]
        gaps = [
            ["Drug interaction severity for current combination", "Renal clearance impact"],
            ["Age-adjusted dosing recommendations"],
            [],
        ]

        idx = min(iteration - 1, len(queries) - 1)

        return ThinkStep(
            iteration=iteration,
            partial_reasoning=(
                f"[Mock iteration {iteration}] Analysing clinical context. "
                f"Identified {3 - iteration} remaining knowledge gaps."
            ),
            knowledge_gaps=gaps[idx],
            retrieval_query=queries[idx] if base_confidence < 0.90 else None,
            confidence=round(base_confidence, 2),
        )

    async def assess(
        self,
        system_prompt: str,
        user_message: str,
        *,
        timeout: float,
    ) -> FinalAssessment:
        return FinalAssessment(
            risks_identified=[
                "Potential interaction between bronchodilator and antihypertensive agents",
                "T2DM patient requires glucose monitoring during acute illness",
                "Renal function should be re-checked given current medication load",
            ],
            assessment_summary=(
                "Patient with T2DM and HTN presenting with cough and fever. "
                "Prescribed bronchodilator is appropriate. Blood-pressure monitoring "
                "advised due to beta-agonist sympathomimetic effects. "
                "HbA1c 7.8 % suggests sub-optimal glycaemic control — consider "
                "endocrinology referral if not improving."
            ),
            triage_instructions=(
                "Monitor BP twice daily. Take medicines strictly after meals. "
                "If dizziness or chest pain occurs, seek emergency care immediately."
            ),
            red_flags=[],
            needs_human_review=False,
            confidence=0.88,
        )
