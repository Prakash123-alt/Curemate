"""Retriever sub-package — pluggable knowledge sources for RAT.

Available retrievers:
  • ``CallbackRetriever`` — wrap any async function
  • ``CompositeRetriever`` — fan-out to multiple sources with scoring
  • ``Neo4jMedicalRetriever`` — Neo4j knowledge graph (drug interactions, CYP450, etc.)
"""

from curemate_rat.retrievers.base import BaseRetriever
from curemate_rat.retrievers.callback import CallbackRetriever
from curemate_rat.retrievers.composite import CompositeRetriever, ScoredEvidence

# Neo4j retriever imported lazily to avoid hard neo4j dependency
try:
    from curemate_rat.retrievers.neo4j_medical import Neo4jMedicalRetriever
except ImportError:  # neo4j package not installed
    Neo4jMedicalRetriever = None  # type: ignore[misc,assignment]

__all__ = [
    "BaseRetriever",
    "CallbackRetriever",
    "CompositeRetriever",
    "ScoredEvidence",
    "Neo4jMedicalRetriever",
]
