"""
CureMate RAT — Retrieval-Augmented Thinking Engine (v2)
========================================================

A **standalone**, provider-agnostic, production-grade implementation of
Retrieval-Augmented Thinking for clinical (and general) AI applications.

v2 adds:
  • **Neo4j Knowledge Graph** — drug interactions, CYP450 metabolism,
    contraindications, allergy cross-reactivity
  • **Composite Retriever** — fan-out to multiple sources with evidence scoring
  • **Evidence Citations** — full audit trail for regulatory compliance
  • **Drug Safety Findings** — structured extraction from graph evidence
  • **Retry with backoff** — resilient provider calls

Quick start::

    from curemate_rat import RATEngine, RATConfig
    from curemate_rat.retrievers.composite import CompositeRetriever
    from curemate_rat.retrievers.neo4j_medical import Neo4jMedicalRetriever

    config = RATConfig.from_env()
    composite = CompositeRetriever()
    composite.add("neo4j_kg", Neo4jMedicalRetriever.from_env(), weight=1.0)

    engine = RATEngine(config, retriever=composite)
    result = await engine.run("Patient 55M with T2DM, prescribed Metformin + Enalapril")
    print(result.assessment.assessment_summary)
    print(f"Safety findings: {len(result.assessment.drug_safety_findings)}")

For integration with the existing medcure agent, see
``curemate_rat.adapters.medcure``.
"""

from __future__ import annotations

from curemate_rat.config import RATConfig
from curemate_rat.engine import RATEngine
from curemate_rat.exceptions import (
    RATConfigError,
    RATError,
    RATParseError,
    RATProviderError,
    RATRetrieverError,
    RATTimeoutError,
)
from curemate_rat.models import (
    DrugSafetyFinding,
    EvidenceCitation,
    FinalAssessment,
    RATResult,
    ThinkStep,
)

__version__ = "2.0.0"

__all__ = [
    # core
    "RATEngine",
    "RATConfig",
    # models
    "RATResult",
    "ThinkStep",
    "FinalAssessment",
    "EvidenceCitation",
    "DrugSafetyFinding",
    # exceptions
    "RATError",
    "RATConfigError",
    "RATProviderError",
    "RATTimeoutError",
    "RATRetrieverError",
    "RATParseError",
]
