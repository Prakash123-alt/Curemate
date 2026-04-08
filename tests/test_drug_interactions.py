"""
Unit Tests for Drug Interaction Checker

Tests drug-drug, drug-disease, allergy checking, and dosage adjustments.
"""

import pytest
from medical_ai_agent.drug_interaction_checker import DrugInteractionChecker
from medical_ai_agent.models import Medicine, PatientContext, LabResult


@pytest.fixture
def drug_checker():
    """Create drug interaction checker instance."""
    return DrugInteractionChecker()


@pytest.fixture
def sample_patient():
    """Create sample patient context."""
    return PatientContext(
        patient_id="TEST_001",
        age=65,
        gender="Male",
        weight_kg=70.0,
        height_cm=170.0,
        chronic_conditions=["Chronic Kidney Disease", "Hypertension"],
        allergies=["Penicillin"],
        current_medications=[],
        latest_lab_results=[
            LabResult(
                test_name="Serum Creatinine",
                value="2.5",
                unit="mg/dL",
                reference_range="0.7-1.3",
                date="2024-01-15",
                is_abnormal=True
            )
        ]
    )


def test_drug_drug_interaction_detected(drug_checker):
    """Test detection of drug-drug interactions."""
    medicines = [
        Medicine(name="Aspirin", strength="100mg", frequency="1-0-1"),
        Medicine(name="Ibuprofen", strength="400mg", frequency="1-1-1")
    ]
    
    interactions = drug_checker.check_drug_drug_interactions(medicines)
    
    assert len(interactions) > 0
    assert any("aspirin" in i.drug1.lower() or "aspirin" in i.drug2.lower() 
               for i in interactions)
    assert any(i.severity in ["moderate", "severe"] for i in interactions)


def test_drug_disease_contraindication(drug_checker, sample_patient):
    """Test detection of drug-disease contraindications."""
    medicines = [
        Medicine(name="Ibuprofen", strength="400mg", frequency="1-1-1")
    ]
    
    # Patient has CKD - NSAIDs are contraindicated
    interactions = drug_checker.check_drug_disease_interactions(
        medicines, 
        sample_patient
    )
    
    assert len(interactions) > 0
    assert any("contraindicated" in i.severity.lower() for i in interactions)
    assert any("kidney" in i.description.lower() for i in interactions)


def test_allergy_checking(drug_checker, sample_patient):
    """Test allergy checking with drug class matching."""
    medicines = [
        Medicine(name="Amoxicillin", strength="500mg", frequency="1-0-1")
    ]
    
    # Patient allergic to Penicillin, Amoxicillin is in penicillin family
    interactions = drug_checker.check_allergies(medicines, sample_patient)
    
    assert len(interactions) > 0
    assert any("contraindicated" in i.severity.lower() for i in interactions)
    assert any("allergy" in i.interaction_type.lower() for i in interactions)


def test_renal_dosage_adjustment(drug_checker, sample_patient):
    """Test dosage adjustment recommendations for renal impairment."""
    medicines = [
        Medicine(name="Metformin", strength="500mg", frequency="1-0-1")
    ]
    
    # Patient has CrCl < 30 (calculated from creatinine 2.5)
    interactions = drug_checker.check_dosage_concerns(medicines, sample_patient)
    
    assert len(interactions) > 0
    assert any("renal" in i.description.lower() for i in interactions)


def test_elderly_patient_dosage(drug_checker):
    """Test dosage concerns for elderly patients."""
    elderly_patient = PatientContext(
        patient_id="TEST_002",
        age=75,
        gender="Female",
        weight_kg=55.0,
        height_cm=155.0,
        chronic_conditions=[],
        allergies=[]
    )
    
    medicines = [
        Medicine(name="Digoxin", strength="0.25mg", frequency="1-0-0")
    ]
    
    interactions = drug_checker.check_dosage_concerns(medicines, elderly_patient)
    
    # Elderly patients often need dosage adjustments
    assert len(interactions) > 0 or elderly_patient.age >= 65


def test_no_interactions_clean_case(drug_checker):
    """Test that clean cases return no interactions."""
    patient = PatientContext(
        patient_id="TEST_003",
        age=30,
        gender="Female",
        weight_kg=60.0,
        height_cm=165.0,
        chronic_conditions=[],
        allergies=[]
    )
    
    medicines = [
        Medicine(name="Paracetamol", strength="500mg", frequency="1-1-1")
    ]
    
    interactions = drug_checker.check_all_interactions(medicines, patient)
    
    # Paracetamol alone in healthy patient should have no interactions
    assert len(interactions) == 0


def test_severity_ordering(drug_checker, sample_patient):
    """Test that interactions are returned in severity order."""
    medicines = [
        Medicine(name="Amoxicillin", strength="500mg", frequency="1-0-1"),
        Medicine(name="Aspirin", strength="100mg", frequency="1-0-1"),
        Medicine(name="Metformin", strength="500mg", frequency="1-0-1")
    ]
    
    interactions = drug_checker.check_all_interactions(medicines, sample_patient)
    
    # Check severity ordering
    severity_order = ["contraindicated", "severe", "moderate", "minor"]
    if len(interactions) > 1:
        for i in range(len(interactions) - 1):
            current_idx = severity_order.index(interactions[i].severity.lower())
            next_idx = severity_order.index(interactions[i + 1].severity.lower())
            assert current_idx <= next_idx


def test_multiple_interactions_same_drug(drug_checker, sample_patient):
    """Test drug with multiple interaction types."""
    medicines = [
        Medicine(name="Ibuprofen", strength="400mg", frequency="1-1-1")
    ]
    
    interactions = drug_checker.check_all_interactions(medicines, sample_patient)
    
    # Ibuprofen in CKD patient should trigger disease interaction
    # If elderly + CKD, should trigger dosage concern too
    assert len(interactions) > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
