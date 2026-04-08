"""
CureMate RAT — Configuration
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A single ``RATConfig`` object controls every tuneable knob.
Construct it explicitly, or use the ``from_env()`` / ``for_testing()``
class-methods for common setups.
"""

from __future__ import annotations

import os
from typing import Optional

from pydantic import BaseModel, Field, model_validator


class RATConfig(BaseModel):
    """Immutable configuration for a RAT engine instance."""

    # ── iteration control ────────────────────────────────────────────────
    max_iterations: int = Field(
        default=3, ge=1, le=10,
        description="Maximum think-retrieve cycles before forcing a final assessment.",
    )
    confidence_threshold: float = Field(
        default=0.80, ge=0.0, le=1.0,
        description="Stop iterating once self-assessed confidence >= this value.",
    )

    # ── LLM provider ────────────────────────────────────────────────────
    provider: str = Field(
        default="deepseek",
        description="LLM backend identifier: 'deepseek' | 'openai' | 'mock'.",
    )
    api_key: str = Field(
        default="",
        description="API key for the chosen provider.",
    )
    base_url: str = Field(
        default="https://api.deepseek.com/v1",
        description="Base URL for an OpenAI-compatible endpoint.",
    )
    model: str = Field(
        default="deepseek-reasoner",
        description="Model name sent in the API request.",
    )
    temperature: float = Field(
        default=0.0, ge=0.0, le=2.0,
        description="Sampling temperature for the LLM.",
    )

    # ── timeouts (seconds) ──────────────────────────────────────────────
    think_timeout: float = Field(
        default=60.0, gt=0,
        description="Seconds allowed per think call.",
    )
    assess_timeout: float = Field(
        default=90.0, gt=0,
        description="Seconds allowed for the final assessment call.",
    )
    retrieve_timeout: float = Field(
        default=15.0, gt=0,
        description="Seconds allowed per retrieval call.",
    )

    # ── prompt templates (override for non-medical domains) ─────────────
    think_system_prompt: str = Field(
        default=(
            "You are an expert clinical pharmacology AI performing iterative "
            "Retrieval-Augmented Thinking (RAT) for medication safety analysis.\n\n"
            "Your knowledge covers:\n"
            "• Drug-drug interactions (DDIs) and their mechanisms\n"
            "• CYP450 enzyme-mediated pharmacokinetic interactions\n"
            "• Drug-disease contraindications with severity grading\n"
            "• Drug-class allergy cross-reactivity (e.g. penicillin → cephalosporin)\n"
            "• Renal/hepatic dose adjustments\n"
            "• AIIMS Standard Treatment Guidelines\n\n"
            "At each RAT iteration you must:\n"
            "1. Analyze the clinical data, drug safety findings, and evidence gathered so far.\n"
            "2. Identify specific knowledge gaps — prioritize SAFETY-CRITICAL gaps first:\n"
            "   a. Unknown drug interactions among prescribed medications\n"
            "   b. Missing contraindication checks for patient conditions\n"
            "   c. Unclear dosage appropriateness for renal/hepatic function\n"
            "   d. Potential CYP450 metabolic pathway conflicts\n"
            "3. Formulate ONE precise retrieval query to fill the most critical gap.\n"
            "4. Self-assess your confidence (0.0–1.0) accounting for:\n"
            "   - Have ALL drug pairs been checked for interactions?\n"
            "   - Are there contraindication risks to patient conditions?\n"
            "   - Is dosage appropriate for the patient's organ function?\n\n"
            "Respond ONLY with valid JSON matching this schema:\n"
            '{"partial_reasoning": "...", "knowledge_gaps": ["..."], '
            '"retrieval_query": "...", "confidence": 0.X}'
        ),
        description="System prompt for each think iteration.",
    )
    assess_system_prompt: str = Field(
        default=(
            "You are an expert clinical pharmacology AI.  Based on the complete "
            "clinical context, ALL evidence from the knowledge graph, and "
            "drug safety findings, produce your FINAL clinical assessment.\n\n"
            "You MUST address:\n"
            "1. ALL drug-drug interactions found (with severity and mechanism)\n"
            "2. ALL drug-disease contraindications for the patient's conditions\n"
            "3. CYP450 metabolic conflicts between concurrent medications\n"
            "4. Allergy cross-reactivity risks\n"
            "5. Dosage adjustment needs (renal function, age, weight)\n"
            "6. Red flags requiring immediate clinical attention\n"
            "7. Whether a human clinician review is needed (set true for any SEVERE+ finding)\n\n"
            "Severity classification:\n"
            "  • CONTRAINDICATED = must not be prescribed together\n"
            "  • SEVERE = high risk; requires intervention or close monitoring\n"
            "  • MODERATE = clinically significant; monitor or adjust\n"
            "  • MINOR = low risk; awareness only\n\n"
            "Respond ONLY with valid JSON matching this schema:\n"
            '{"risks_identified": [...], "assessment_summary": "...", '
            '"triage_instructions": "...", "red_flags": [...], '
            '"needs_human_review": true/false, "confidence": 0.X}'
        ),
        description="System prompt for the final assessment.",
    )

    # ── retry ───────────────────────────────────────────────────────────
    max_retries: int = Field(
        default=3, ge=1, le=5,
        description="Number of retry attempts per LLM call before falling back.",
    )

    # ── misc ────────────────────────────────────────────────────────────
    fallback_to_mock: bool = Field(
        default=True,
        description="If True, silently use mock provider when api_key is empty.",
    )

    # ── validators ──────────────────────────────────────────────────────
    @model_validator(mode="after")
    def _auto_mock_when_no_key(self) -> "RATConfig":
        if not self.api_key and self.fallback_to_mock:
            object.__setattr__(self, "provider", "mock")
        return self

    # ── factory class-methods ───────────────────────────────────────────
    @classmethod
    def from_env(cls, prefix: str = "") -> "RATConfig":
        """Build config from environment variables.

        Reads (with optional prefix):
            {prefix}DEEPSEEK_API_KEY, {prefix}RAT_MAX_ITERATIONS,
            {prefix}RAT_CONFIDENCE_THRESHOLD, {prefix}DEEPSEEK_BASE_URL,
            {prefix}DEEPSEEK_MODEL
        """
        p = prefix
        return cls(
            api_key=os.getenv(f"{p}DEEPSEEK_API_KEY", ""),
            max_iterations=int(os.getenv(f"{p}RAT_MAX_ITERATIONS", "3")),
            confidence_threshold=float(
                os.getenv(f"{p}RAT_CONFIDENCE_THRESHOLD", "0.80")
            ),
            base_url=os.getenv(
                f"{p}DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"
            ),
            model=os.getenv(f"{p}DEEPSEEK_MODEL", "deepseek-reasoner"),
        )

    @classmethod
    def for_testing(cls) -> "RATConfig":
        """Preconfigured mock config for unit tests — no API key needed."""
        return cls(
            provider="mock",
            api_key="",
            max_iterations=2,
            confidence_threshold=0.60,
            fallback_to_mock=True,
        )

    @classmethod
    def from_deepseek(cls, api_key: str, **overrides) -> "RATConfig":
        """Convenience constructor for DeepSeek R1."""
        defaults = dict(
            provider="deepseek",
            api_key=api_key,
            base_url="https://api.deepseek.com/v1",
            model="deepseek-reasoner",
        )
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def from_openai(cls, api_key: str, model: str = "gpt-4o", **overrides) -> "RATConfig":
        """Convenience constructor for OpenAI."""
        defaults = dict(
            provider="openai",
            api_key=api_key,
            base_url="https://api.openai.com/v1",
            model=model,
        )
        defaults.update(overrides)
        return cls(**defaults)
