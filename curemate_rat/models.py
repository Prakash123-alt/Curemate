"""
CureMate RAT — Data Models
~~~~~~~~~~~~~~~~~~~~~~~~~~~

Immutable value objects that flow through the RAT pipeline.
Every model is JSON-serialisable and fully type-annotated.

v2.0 additions:
  • ``EvidenceCitation`` — tracks source, score, and evidence type for audit
  • ``DrugSafetyFinding`` — structured drug interaction / contraindication
  • ``FinalAssessment.evidence_citations`` — full audit trail
  • ``FinalAssessment.drug_safety_findings`` — structured safety data
  • ``RATResult.evidence_sources`` — per-source breakdown
"""

from __future__ import annotations

from typing import Dict, List, Optional, Any

from pydantic import BaseModel, Field, field_validator


# ── Evidence provenance (new in v2) ─────────────────────────────────────
class EvidenceCitation(BaseModel):
    """Tracks where a piece of evidence came from — mandatory for audit."""

    text: str = Field(..., description="The raw evidence snippet.")
    source: str = Field(
        default="unknown",
        description="Retriever source name (e.g. 'neo4j_kg', 'aiims_rag').",
    )
    score: float = Field(
        default=0.0, ge=0.0,
        description="Relevance score assigned by the composite retriever.",
    )
    evidence_type: str = Field(
        default="general",
        description="Category: drug_interaction, contraindication, cyp450_conflict, "
                    "allergy, dosage_adjustment, guideline, general.",
    )


# ── Structured drug safety finding (new in v2) ─────────────────────────
class DrugSafetyFinding(BaseModel):
    """A single drug-safety finding from the knowledge graph or checker.

    Provides structured data the LLM and downstream consumers can act on.
    """

    finding_type: str = Field(
        ..., description="drug_interaction | contraindication | cyp450_conflict | "
                         "allergy | dosage_adjustment",
    )
    drug1: str = Field(..., description="Primary drug involved.")
    drug2: Optional[str] = Field(
        default=None, description="Second drug (for drug-drug interactions).",
    )
    severity: str = Field(
        ..., description="contraindicated | severe | moderate | minor",
    )
    detail: str = Field(
        ..., description="Clinical description of the finding.",
    )
    mechanism: Optional[str] = Field(
        default=None, description="Pharmacological mechanism (if known).",
    )
    recommendation: str = Field(
        default="", description="Actionable clinical recommendation.",
    )
    source: str = Field(
        default="", description="Data source (FDA, DrugBank, AIIMS, etc.).",
    )
    evidence_level: Optional[str] = Field(
        default=None, description="A (high) | B (moderate) | C (low).",
    )


# ── Intermediate: one iteration of thinking ─────────────────────────────
class ThinkStep(BaseModel):
    """Output of a single *think* iteration."""

    iteration: int = Field(
        ..., ge=1, description="1-based iteration number."
    )
    partial_reasoning: str = Field(
        ..., description="The model's chain-of-thought for this step."
    )
    knowledge_gaps: List[str] = Field(
        default_factory=list,
        description="Specific gaps the model still needs to fill.",
    )
    retrieval_query: Optional[str] = Field(
        default=None,
        description="Search query to fill the most critical gap.",
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Self-assessed confidence in producing a final answer.",
    )
    evidence_used: List[str] = Field(
        default_factory=list,
        description="Evidence snippets that informed this step.",
    )


# ── Final structured assessment ─────────────────────────────────────────
class FinalAssessment(BaseModel):
    """Produced once the engine decides it has enough evidence."""

    risks_identified: List[str] = Field(
        default_factory=list,
        description="Clinical / domain risks discovered during reasoning.",
    )
    
    @field_validator("risks_identified", mode="before")
    @classmethod
    def _flatten_risks(cls, v: Any) -> Any:
        # Prevent LLM hallucination where it returns a list of dictionaries instead of strings
        if isinstance(v, list):
            flattened = []
            for item in v:
                if isinstance(item, dict):
                    # Combine all dict values into a single string
                    flattened.append(" - ".join(str(val) for val in item.values() if str(val).strip()))
                else:
                    flattened.append(str(item))
            return flattened
        return v
    assessment_summary: str = Field(
        ..., description="Human-readable summary of the reasoning outcome.",
    )
    triage_instructions: str = Field(
        default="", description="Actionable patient-facing instructions.",
    )
    red_flags: List[str] = Field(
        default_factory=list,
        description="Emergency-level triggers (e.g. 'sepsis', 'anaphylaxis').",
    )
    needs_human_review: bool = Field(
        default=False,
        description="True when the engine recommends expert verification.",
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0,
        description="Overall confidence in the final output.",
    )
    # v2 additions
    evidence_citations: List[EvidenceCitation] = Field(
        default_factory=list,
        description="Full audit trail of evidence used in this assessment.",
    )
    drug_safety_findings: List[DrugSafetyFinding] = Field(
        default_factory=list,
        description="Structured drug-safety findings from the knowledge graph.",
    )


# ── Envelope returned by RATEngine.run() ────────────────────────────────
class RATResult(BaseModel):
    """Complete result of a RAT session — always returned, even on fallback."""

    assessment: FinalAssessment
    think_steps: List[ThinkStep] = Field(default_factory=list)

    total_iterations: int = Field(
        ..., ge=0, description="How many think-retrieve cycles were executed.",
    )
    queries_made: List[str] = Field(
        default_factory=list,
        description="Every retrieval query that was issued.",
    )
    evidence_collected: List[str] = Field(
        default_factory=list,
        description="Every evidence snippet returned by the retriever.",
    )
    duration_seconds: float = Field(
        ..., ge=0.0, description="Wall-clock time of the full run.",
    )
    provider_used: str = Field(
        ..., description="Name of the LLM provider that powered the session.",
    )
    correlation_id: str = Field(
        default="", description="Logging correlation ID for this run.",
    )
    # v2 additions
    evidence_sources: Dict[str, int] = Field(
        default_factory=dict,
        description="Breakdown of evidence count per retriever source.",
    )
    drug_safety_summary: Dict[str, int] = Field(
        default_factory=dict,
        description="Count of findings by severity (contraindicated, severe, moderate, minor).",
    )
