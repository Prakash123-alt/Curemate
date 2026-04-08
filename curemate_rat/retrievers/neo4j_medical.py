"""
CureMate RAT — Neo4j Medical Knowledge Graph Retriever
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A retriever that queries the Neo4j knowledge graph for structured
medical evidence: drug interactions, CYP450 conflicts, contraindications,
allergy cross-reactivity, dosage adjustments, and clinical pathways.

Unlike text-based RAG, this retriever returns **relationship-aware**
evidence: "Atorvastatin is metabolized by CYP3A4, which is inhibited by
Amiodarone — predicting 2× increased statin exposure and rhabdomyolysis
risk."

Graceful degradation
--------------------
If Neo4j is unavailable (no driver, connection refused, etc.), the
retriever returns an empty list and logs a warning.  The engine continues
with whatever other retrievers are available.

Usage::

    from curemate_rat.retrievers.neo4j_medical import Neo4jMedicalRetriever

    retriever = Neo4jMedicalRetriever(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="changeme",
    )
    # Or from environment:
    retriever = Neo4jMedicalRetriever.from_env()

    evidence = await retriever.retrieve("drug interactions for Metformin, Enalapril")
"""

from __future__ import annotations

import os
import re
from typing import Any, Dict, List, Optional

from curemate_rat._logging import get_logger
from curemate_rat.exceptions import RATRetrieverError
from curemate_rat.knowledge.queries import MedicalQueries
from curemate_rat.retrievers.base import BaseRetriever

logger = get_logger(__name__)


class Neo4jMedicalRetriever(BaseRetriever):
    """Graph-based medical evidence retriever backed by Neo4j.

    Extracts drug names and condition names from the query text,
    then runs structured Cypher queries to find interactions,
    contraindications, CYP450 conflicts, and more.

    If Neo4j is not available, falls back gracefully (returns []).
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "",
        database: str = "neo4j",
        *,
        patient_conditions: Optional[List[str]] = None,
        patient_allergies: Optional[List[str]] = None,
    ) -> None:
        self._uri = uri
        self._user = user
        self._password = password
        self._database = database
        self._driver: Any = None

        # Patient context (set once, reused across queries)
        self._conditions = patient_conditions or []
        self._allergies = patient_allergies or []

        # Known drug names from the KG (populated lazily)
        self._known_drugs: Optional[set] = None

    # ── Factory ──────────────────────────────────────────────────────
    @classmethod
    def from_env(
        cls,
        *,
        patient_conditions: Optional[List[str]] = None,
        patient_allergies: Optional[List[str]] = None,
    ) -> "Neo4jMedicalRetriever":
        """Create from environment variables.

        Reads:  NEO4J_URI, NEO4J_USER, NEO4J_PASSWORD, NEO4J_DATABASE
        """
        return cls(
            uri=os.getenv("NEO4J_URI", "bolt://localhost:7687"),
            user=os.getenv("NEO4J_USER", "neo4j"),
            password=os.getenv("NEO4J_PASSWORD", ""),
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
            patient_conditions=patient_conditions,
            patient_allergies=patient_allergies,
        )

    # ── Patient context (mutable) ────────────────────────────────────
    def set_patient_context(
        self,
        conditions: List[str] | None = None,
        allergies: List[str] | None = None,
    ) -> None:
        """Update patient conditions/allergies for subsequent queries."""
        if conditions is not None:
            self._conditions = conditions
        if allergies is not None:
            self._allergies = allergies

    # ── BaseRetriever interface ──────────────────────────────────────
    async def retrieve(self, query: str, k: int = 10) -> List[str]:
        """Extract drug/condition names from *query* and run structured
        Cypher lookups against the medical knowledge graph.

        The 'k' parameter caps the total number of evidence snippets
        returned (sorted by severity).
        """
        try:
            driver = await self._get_driver()
            if driver is None:
                return []

            # Extract drug and condition names from query text
            drug_names = await self._extract_drug_names(query, driver)
            condition_names = self._extract_conditions(query)

            # Merge in patient-level context
            all_conditions = list(set(self._conditions + condition_names))
            all_allergies = list(set(self._allergies))

            if not drug_names:
                logger.info("No drug names found in query — no graph evidence.")
                return []

            # Run all relevant queries
            evidence: List[str] = []

            # 1. Direct drug-drug interactions
            evidence.extend(
                await self._run_drug_interactions(driver, drug_names)
            )

            # 2. CYP450 metabolic conflicts
            evidence.extend(
                await self._run_cyp450(driver, drug_names)
            )

            # 3. Drug-disease contraindications
            if all_conditions:
                evidence.extend(
                    await self._run_contraindications(driver, drug_names, all_conditions)
                )

            # 4. Allergy cross-reactivity
            if all_allergies:
                evidence.extend(
                    await self._run_allergy_check(driver, drug_names, all_allergies)
                )

            # 5. Dosage adjustments
            if all_conditions:
                evidence.extend(
                    await self._run_dosage_adjustments(driver, drug_names, all_conditions)
                )

            logger.info(
                "Neo4j retriever found %d evidence items for %d drugs",
                len(evidence), len(drug_names),
            )
            return evidence[:k]

        except Exception as exc:
            logger.warning("Neo4j retrieval failed: %s", exc)
            return []

    # ── Driver management ────────────────────────────────────────────
    async def _get_driver(self) -> Any:
        """Lazy-init the Neo4j async driver."""
        if self._driver is not None:
            return self._driver
        try:
            import neo4j
            self._driver = neo4j.AsyncGraphDatabase.driver(
                self._uri,
                auth=(self._user, self._password),
            )
            # Quick connectivity check
            await self._driver.verify_connectivity()
            logger.info("Neo4j connected: %s", self._uri)
            return self._driver
        except ImportError:
            logger.warning(
                "neo4j package not installed. Install with: pip install neo4j"
            )
            return None
        except Exception as exc:
            logger.warning("Neo4j connection failed (%s) — graph retriever disabled.", exc)
            self._driver = None
            return None

    async def close(self) -> None:
        """Close the Neo4j driver."""
        if self._driver:
            await self._driver.close()
            self._driver = None

    # ── Drug-name extraction ─────────────────────────────────────────
    async def _load_known_drugs(self, driver) -> set:
        """One-time load of all drug names from the graph for matching."""
        if self._known_drugs is not None:
            return self._known_drugs
        try:
            async with driver.session(database=self._database) as session:
                result = await session.run("MATCH (d:Drug) RETURN d.name AS name")
                records = [r async for r in result]
                self._known_drugs = {
                    r["name"].lower() for r in records if r["name"]
                }
            logger.debug("Loaded %d known drug names from KG.", len(self._known_drugs))
        except Exception:
            self._known_drugs = set()
        return self._known_drugs

    async def _extract_drug_names(self, text: str, driver) -> List[str]:
        """Extract drug names that exist in the knowledge graph from free text.

        Uses a simple but effective approach: tokenise the text and match
        against the graph's drug catalogue.
        """
        known = await self._load_known_drugs(driver)
        if not known:
            return []

        # Normalise text and split into candidate tokens of 1-3 words
        text_lower = text.lower()
        # Also try to split on commas, "and", semicolons
        parts = re.split(r'[,;]\s*|\band\b', text_lower)

        found: set = set()
        for part in parts:
            part = part.strip()
            words = part.split()
            # Check 1-word, 2-word, 3-word candidates
            for n in range(min(3, len(words)), 0, -1):
                for i in range(len(words) - n + 1):
                    candidate = " ".join(words[i:i+n]).strip(" .,:()")
                    if candidate in known:
                        # Return original case from KG
                        found.add(candidate)

        # Map back to original case
        original_case = {}
        for drug in known:
            original_case[drug] = drug  # lowercase → lowercase
        
        # We need the proper case — re-query
        if found:
            async with driver.session(database=self._database) as session:
                result = await session.run(
                    "MATCH (d:Drug) WHERE toLower(d.name) IN $names RETURN d.name AS name",
                    names=list(found),
                )
                records = [r async for r in result]
                return [r["name"] for r in records]

        return list(found)

    def _extract_conditions(self, text: str) -> List[str]:
        """Simple keyword extraction for conditions from query text."""
        # Common condition keywords mapping
        condition_map = {
            "diabetes": "Type 2 Diabetes Mellitus",
            "t2dm": "Type 2 Diabetes Mellitus",
            "type 2 diabetes": "Type 2 Diabetes Mellitus",
            "t1dm": "Type 1 Diabetes Mellitus",
            "hypertension": "Hypertension",
            "htn": "Hypertension",
            "heart failure": "Heart Failure",
            "chf": "Heart Failure",
            "ckd": "Chronic Kidney Disease",
            "kidney disease": "Chronic Kidney Disease",
            "renal": "Chronic Kidney Disease",
            "asthma": "Asthma",
            "copd": "COPD",
            "ulcer": "Peptic Ulcer Disease",
            "gerd": "GERD",
            "liver": "Hepatic Impairment",
            "hepatic": "Hepatic Impairment",
            "cirrhosis": "Cirrhosis",
            "epilepsy": "Epilepsy",
            "seizure": "Epilepsy",
            "depression": "Depression",
            "anxiety": "Anxiety Disorder",
            "gout": "Gout",
            "arthritis": "Osteoarthritis",
            "rheumatoid": "Rheumatoid Arthritis",
            "uti": "UTI",
            "pneumonia": "Pneumonia",
            "dvt": "DVT",
            "af": "Atrial Fibrillation",
            "atrial fibrillation": "Atrial Fibrillation",
        }
        text_lower = text.lower()
        found = set()
        for keyword, condition in condition_map.items():
            if keyword in text_lower:
                found.add(condition)
        return list(found)

    # ── Query runners ────────────────────────────────────────────────
    async def _run_query(self, driver, cypher: str, params: dict) -> List[dict]:
        """Execute a Cypher query and return records as dicts."""
        async with driver.session(database=self._database) as session:
            result = await session.run(cypher, **params)
            return [dict(r) async for r in result]

    async def _run_drug_interactions(
        self, driver, drug_names: List[str]
    ) -> List[str]:
        cypher, params = MedicalQueries.drug_drug_interactions(drug_names)
        records = await self._run_query(driver, cypher, params)
        snippets = []
        for r in records:
            snippets.append(
                f"[DRUG INTERACTION — {r['severity'].upper()}] "
                f"{r['drug1']} + {r['drug2']}: {r['clinical_effect']}. "
                f"Mechanism: {r['mechanism']}. "
                f"Recommendation: {r['recommendation']} "
                f"(Source: {r['source']}, Evidence: {r['evidence_level']})"
            )
        return snippets

    async def _run_cyp450(self, driver, drug_names: List[str]) -> List[str]:
        cypher, params = MedicalQueries.cyp450_interactions(drug_names)
        records = await self._run_query(driver, cypher, params)
        snippets = []
        for r in records:
            snippets.append(
                f"[CYP450 CONFLICT] {r['affecting_drug']} is a {r['effect_type']} of "
                f"{r['enzyme']}, which metabolises {r['substrate_drug']}. "
                f"Predicted effect: {r['predicted_effect']}. "
                f"Recommendation: {r['recommendation']}"
            )
        return snippets

    async def _run_contraindications(
        self, driver, drug_names: List[str], conditions: List[str]
    ) -> List[str]:
        cypher, params = MedicalQueries.contraindication_check(drug_names, conditions)
        records = await self._run_query(driver, cypher, params)
        snippets = []
        for r in records:
            snippets.append(
                f"[CONTRAINDICATION — {r['severity'].upper()}] "
                f"{r['drug']} in {r['condition']} (ICD-10: {r['icd10']}): "
                f"{r['reason']}. "
                f"Recommendation: {r['recommendation']}"
            )
        return snippets

    async def _run_allergy_check(
        self, driver, drug_names: List[str], allergies: List[str]
    ) -> List[str]:
        cypher, params = MedicalQueries.allergy_check(drug_names, allergies)
        records = await self._run_query(driver, cypher, params)
        snippets = []
        for r in records:
            snippets.append(
                f"[ALLERGY — CONTRAINDICATED] {r['drug']}: {r['reason']}. "
                f"Cross-reactive classes: {', '.join(r['cross_reactive_classes'])}. "
                f"{r['recommendation']}"
            )
        return snippets

    async def _run_dosage_adjustments(
        self, driver, drug_names: List[str], conditions: List[str]
    ) -> List[str]:
        cypher, params = MedicalQueries.dosage_adjustments(drug_names, conditions)
        records = await self._run_query(driver, cypher, params)
        snippets = []
        for r in records:
            snippets.append(
                f"[DOSE ADJUSTMENT] {r['drug']} in {r['condition']} "
                f"({r['population']} population, factor: {r['adjustment_factor']}): "
                f"{r['recommendation']}"
            )
        return snippets
