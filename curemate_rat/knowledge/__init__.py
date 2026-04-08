"""
CureMate RAT — Medical Knowledge Graph
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Neo4j-backed knowledge graph for drug interactions, clinical pathways,
pharmacokinetics (CYP450 metabolism), and medical ontology traversal.

Sub-modules:
    schema   — Cypher DDL for the knowledge graph
    seed     — Clinically-validated seed data
    queries  — Pre-built parameterised Cypher queries
"""

from curemate_rat.knowledge.schema import SCHEMA_CYPHER, ensure_schema
from curemate_rat.knowledge.seed import SEED_CYPHER, seed_knowledge_graph
from curemate_rat.knowledge.queries import MedicalQueries

__all__ = [
    "SCHEMA_CYPHER",
    "ensure_schema",
    "SEED_CYPHER",
    "seed_knowledge_graph",
    "MedicalQueries",
]
