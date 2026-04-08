"""
Tests for the Medical Knowledge Graph queries and data models.
"""

from __future__ import annotations

import pytest

from curemate_rat.knowledge.queries import MedicalQueries
from curemate_rat.knowledge.schema import SCHEMA_CYPHER
from curemate_rat.knowledge.seed import SEED_CYPHER
from curemate_rat.models import DrugSafetyFinding, EvidenceCitation


# ── Schema & Seed structural tests ──────────────────────────────────────

class TestSchemaValidity:
    def test_schema_has_constraints(self):
        constraint_stmts = [s for s in SCHEMA_CYPHER if "CONSTRAINT" in s.upper()]
        assert len(constraint_stmts) >= 5, "Expected at least 5 constraint statements"

    def test_schema_has_indexes(self):
        index_stmts = [s for s in SCHEMA_CYPHER if "INDEX" in s.upper()]
        assert len(index_stmts) >= 4, "Expected at least 4 index statements"

    def test_schema_covers_core_labels(self):
        all_text = " ".join(SCHEMA_CYPHER)
        for label in ["Drug", "Condition", "Enzyme", "DrugClass"]:
            assert label in all_text, f"Schema missing constraint for {label}"


class TestSeedData:
    def test_seed_has_all_categories(self):
        all_text = " ".join(SEED_CYPHER)
        assert "DrugClass" in all_text
        assert ":Drug" in all_text
        assert ":Condition" in all_text
        assert ":Enzyme" in all_text
        assert "INTERACTS_WITH" in all_text
        assert "CONTRAINDICATED_IN" in all_text
        assert "METABOLIZED_BY" in all_text
        assert "TREATS" in all_text
        assert "CAUSES_ALLERGY" in all_text
        assert "REQUIRES_DOSE_ADJUST" in all_text

    def test_seed_statements_are_nonempty(self):
        for i, stmt in enumerate(SEED_CYPHER):
            assert len(stmt.strip()) > 10, f"Seed statement {i} is empty or trivial"

    def test_seed_count(self):
        assert len(SEED_CYPHER) >= 8, "Expected at least 8 seed batches"


# ── Cypher query structural tests ───────────────────────────────────────

class TestMedicalQueries:
    def test_drug_drug_interactions_query(self):
        cypher, params = MedicalQueries.drug_drug_interactions(["Aspirin", "Warfarin"])
        assert "$drugs" in cypher
        assert params["drugs"] == ["Aspirin", "Warfarin"]
        assert "INTERACTS_WITH" in cypher

    def test_cyp450_interactions_query(self):
        cypher, params = MedicalQueries.cyp450_interactions(["Atorvastatin", "Amiodarone"])
        assert "METABOLIZED_BY" in cypher
        assert "substrate" in cypher
        assert "inhibitor" in cypher

    def test_contraindication_check_query(self):
        cypher, params = MedicalQueries.contraindication_check(
            ["Metformin"], ["Chronic Kidney Disease"]
        )
        assert "CONTRAINDICATED_IN" in cypher
        assert params["conditions"] == ["Chronic Kidney Disease"]

    def test_allergy_check_query(self):
        cypher, params = MedicalQueries.allergy_check(
            ["Amoxicillin"], ["Penicillin"]
        )
        assert "CAUSES_ALLERGY" in cypher
        assert params["allergies"] == ["Penicillin"]

    def test_treatment_options_query(self):
        cypher, params = MedicalQueries.treatment_options("Hypertension")
        assert "TREATS" in cypher
        assert params["condition"] == "Hypertension"

    def test_dosage_adjustments_query(self):
        cypher, params = MedicalQueries.dosage_adjustments(
            ["Digoxin"], ["Chronic Kidney Disease"]
        )
        assert "REQUIRES_DOSE_ADJUST" in cypher

    def test_full_safety_scan_query(self):
        cypher, params = MedicalQueries.full_safety_scan(
            drug_names=["Aspirin", "Warfarin"],
            conditions=["Heart Failure"],
            allergies=["Penicillin"],
        )
        assert "INTERACTS_WITH" in cypher
        assert "CONTRAINDICATED_IN" in cypher
        assert "CAUSES_ALLERGY" in cypher
        assert params["drugs"] == ["Aspirin", "Warfarin"]

    def test_find_alternatives_query(self):
        cypher, params = MedicalQueries.find_alternatives(
            "Metformin", "Type 2 Diabetes Mellitus", ["Biguanide"]
        )
        assert "TREATS" in cypher
        assert params["exclude_drug"] == "Metformin"
        assert params["exclude_classes"] == ["Biguanide"]

    def test_drug_class_for_query(self):
        cypher, params = MedicalQueries.drug_class_for(["Atorvastatin"])
        assert "BELONGS_TO" in cypher


# ── New Model tests ─────────────────────────────────────────────────────

class TestEvidenceCitation:
    def test_defaults(self):
        ec = EvidenceCitation(text="some evidence")
        assert ec.source == "unknown"
        assert ec.score == 0.0
        assert ec.evidence_type == "general"

    def test_full_fields(self):
        ec = EvidenceCitation(
            text="Aspirin + Warfarin interaction",
            source="neo4j_kg",
            score=1.75,
            evidence_type="drug_interaction",
        )
        assert ec.source == "neo4j_kg"
        assert ec.score == 1.75


class TestDrugSafetyFinding:
    def test_minimal(self):
        f = DrugSafetyFinding(
            finding_type="drug_interaction",
            drug1="Aspirin",
            severity="severe",
            detail="Bleeding risk",
        )
        assert f.drug2 is None
        assert f.mechanism is None

    def test_full_fields(self):
        f = DrugSafetyFinding(
            finding_type="contraindication",
            drug1="Metformin",
            drug2=None,
            severity="severe",
            detail="Lactic acidosis risk in CKD",
            mechanism="Accumulation due to reduced renal clearance",
            recommendation="Contraindicated if eGFR < 30",
            source="FDA",
            evidence_level="A",
        )
        assert f.source == "FDA"
        assert f.evidence_level == "A"

    def test_serialisation(self):
        f = DrugSafetyFinding(
            finding_type="drug_interaction",
            drug1="Aspirin",
            drug2="Warfarin",
            severity="severe",
            detail="Bleeding risk",
        )
        data = f.model_dump()
        restored = DrugSafetyFinding(**data)
        assert restored.drug1 == "Aspirin"
        assert restored.drug2 == "Warfarin"
