"""
CureMate RAT — Neo4j Knowledge Graph Schema
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Defines the graph data model for the medical knowledge graph.

Node labels
-----------
(:Drug)             — name, generic_name, brand_names[], atc_code, drug_class
(:DrugClass)        — name, description
(:Condition)        — name, icd10_code, category
(:Symptom)          — name, body_system
(:Enzyme)           — name, family (e.g. CYP450), description
(:Guideline)        — source, title, text, version
(:Allergy)          — name, cross_reactive_classes[]

Relationships
-------------
(:Drug)-[:INTERACTS_WITH {severity, mechanism, clinical_effect, recommendation, source, evidence_level}]->(:Drug)
(:Drug)-[:BELONGS_TO]->(:DrugClass)
(:Drug)-[:TREATS]->(:Condition)
(:Drug)-[:CONTRAINDICATED_IN {severity, reason, recommendation}]->(:Condition)
(:Drug)-[:METABOLIZED_BY {role: 'substrate'|'inhibitor'|'inducer'}]->(:Enzyme)
(:Drug)-[:CAUSES_ALLERGY]->(:Allergy)
(:Condition)-[:HAS_SYMPTOM]->(:Symptom)
(:Condition)-[:PARENT_OF]->(:Condition)          -- ontology hierarchy
(:Guideline)-[:RECOMMENDS {strength}]->(:Drug)
(:Guideline)-[:COVERS]->(:Condition)
(:Drug)-[:REQUIRES_DOSE_ADJUST {population, factor, recommendation}]->(:Condition)

Indexes & constraints for query performance.
"""

from __future__ import annotations

from typing import List

# ── Schema DDL ──────────────────────────────────────────────────────────

SCHEMA_CYPHER: List[str] = [
    # ── Constraints (uniqueness + existence) ─────────────────────────
    "CREATE CONSTRAINT drug_name IF NOT EXISTS FOR (d:Drug) REQUIRE d.name IS UNIQUE",
    "CREATE CONSTRAINT condition_name IF NOT EXISTS FOR (c:Condition) REQUIRE c.name IS UNIQUE",
    "CREATE CONSTRAINT enzyme_name IF NOT EXISTS FOR (e:Enzyme) REQUIRE e.name IS UNIQUE",
    "CREATE CONSTRAINT drug_class_name IF NOT EXISTS FOR (dc:DrugClass) REQUIRE dc.name IS UNIQUE",
    "CREATE CONSTRAINT symptom_name IF NOT EXISTS FOR (s:Symptom) REQUIRE s.name IS UNIQUE",
    "CREATE CONSTRAINT guideline_title IF NOT EXISTS FOR (g:Guideline) REQUIRE g.title IS UNIQUE",
    "CREATE CONSTRAINT allergy_name IF NOT EXISTS FOR (a:Allergy) REQUIRE a.name IS UNIQUE",

    # ── Indexes for common lookups ──────────────────────────────────
    "CREATE INDEX drug_atc IF NOT EXISTS FOR (d:Drug) ON (d.atc_code)",
    "CREATE INDEX drug_generic IF NOT EXISTS FOR (d:Drug) ON (d.generic_name)",
    "CREATE INDEX condition_icd IF NOT EXISTS FOR (c:Condition) ON (c.icd10_code)",
    "CREATE INDEX drug_class_idx IF NOT EXISTS FOR (dc:DrugClass) ON (dc.name)",

    # ── Full-text search indexes ────────────────────────────────────
    # (these use CALL syntax — safe to re-run; Neo4j 5+ will skip if exists)
    """
    CREATE FULLTEXT INDEX drug_fulltext IF NOT EXISTS
    FOR (d:Drug) ON EACH [d.name, d.generic_name]
    """,
    """
    CREATE FULLTEXT INDEX condition_fulltext IF NOT EXISTS
    FOR (c:Condition) ON EACH [c.name, c.icd10_code]
    """,
]


async def ensure_schema(driver) -> None:
    """Apply all schema statements to the Neo4j database.

    Args:
        driver: An ``neo4j.AsyncDriver`` instance.
    """
    async with driver.session() as session:
        for stmt in SCHEMA_CYPHER:
            await session.run(stmt.strip())
