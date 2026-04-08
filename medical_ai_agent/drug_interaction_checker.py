"""
Drug Interaction Checker

Checks for drug-drug, drug-disease, and drug-food interactions.
Provides severity scoring and recommendations.

For production, integrate with:
- DrugBank API (https://drugbank.com)
- RxNorm (NLM)
- FDA Drug Interactions Database
"""

import logging
from typing import List, Optional, Dict
from medical_ai_agent.models import Medicine, DrugInteraction, PatientContext

logger = logging.getLogger(__name__)


class DrugInteractionChecker:
    """
    Checks for drug interactions and contraindications.
    
    Current implementation uses a knowledge base.
    For production, integrate with DrugBank API or similar.
    """
    
    def __init__(self):
        """Initialize the interaction checker with knowledge base."""
        self.interaction_database = self._load_interaction_database()
        self.disease_contraindications = self._load_disease_contraindications()
        self.dosage_adjustments = self._load_dosage_adjustments()
    
    def check_all_interactions(
        self,
        medicines: List[Medicine],
        patient_context: PatientContext
    ) -> List[DrugInteraction]:
        """
        Check all types of interactions for given medicines and patient.
        
        Args:
            medicines: List of prescribed medicines
            patient_context: Patient medical history and demographics
        
        Returns:
            List of detected interactions
        """
        interactions = []
        
        # Check drug-drug interactions
        interactions.extend(self.check_drug_drug_interactions(medicines))
        
        # Check drug-disease interactions
        interactions.extend(
            self.check_drug_disease_interactions(medicines, patient_context.chronic_conditions)
        )
        
        # Check for allergy contraindications
        interactions.extend(
            self.check_allergies(medicines, patient_context.allergies)
        )
        
        # Check dosage adjustments needed
        interactions.extend(
            self.check_dosage_concerns(medicines, patient_context)
        )
        
        # Sort by severity
        severity_order = {"contraindicated": 0, "severe": 1, "moderate": 2, "minor": 3}
        interactions.sort(key=lambda x: severity_order.get(x.severity, 4))
        
        return interactions
    
    def check_drug_drug_interactions(
        self,
        medicines: List[Medicine]
    ) -> List[DrugInteraction]:
        """Check for drug-drug interactions."""
        interactions = []
        
        # Check each pair of medicines
        for i, med1 in enumerate(medicines):
            for med2 in medicines[i+1:]:
                interaction = self._check_pair(med1.name, med2.name)
                if interaction:
                    interactions.append(interaction)
        
        return interactions
    
    def check_drug_disease_interactions(
        self,
        medicines: List[Medicine],
        chronic_conditions: List[str]
    ) -> List[DrugInteraction]:
        """Check for drug-disease interactions."""
        interactions = []
        
        for medicine in medicines:
            for condition in chronic_conditions:
                interaction = self._check_disease_contraindication(
                    medicine.name,
                    condition
                )
                if interaction:
                    interactions.append(interaction)
        
        return interactions
    
    def check_allergies(
        self,
        medicines: List[Medicine],
        allergies: List[str]
    ) -> List[DrugInteraction]:
        """Check if any medicine contains allergen."""
        interactions = []
        
        for medicine in medicines:
            for allergy in allergies:
                if self._is_allergic(medicine.name, allergy):
                    interactions.append(DrugInteraction(
                        drug1=medicine.name,
                        drug2=None,
                        interaction_type="drug-allergy",
                        severity="contraindicated",
                        description=f"Patient is allergic to {allergy}. {medicine.name} contains or is related to this allergen.",
                        recommendation="DO NOT PRESCRIBE. Find alternative medication.",
                        source="patient_allergy_record"
                    ))
        
        return interactions
    
    def check_dosage_concerns(
        self,
        medicines: List[Medicine],
        patient_context: PatientContext
    ) -> List[DrugInteraction]:
        """Check if dosage adjustments needed based on patient factors."""
        concerns = []
        
        for medicine in medicines:
            # Check renal function
            if patient_context.creatinine_clearance:
                if patient_context.creatinine_clearance < 30:  # Severe renal impairment
                    if medicine.name.lower() in self.dosage_adjustments.get("renal", []):
                        concerns.append(DrugInteraction(
                            drug1=medicine.name,
                            drug2=None,
                            interaction_type="drug-disease",
                            severity="severe",
                            description=f"Severe renal impairment detected (CrCl: {patient_context.creatinine_clearance} mL/min). {medicine.name} requires dosage adjustment.",
                            recommendation="Reduce dose by 50-75% or increase dosing interval. Consult nephrologist.",
                            source="renal_dosing_guidelines"
                        ))
            
            # Check age-based concerns
            if patient_context.age:
                if patient_context.age >= 65:  # Elderly
                    if medicine.name.lower() in self.dosage_adjustments.get("elderly", []):
                        concerns.append(DrugInteraction(
                            drug1=medicine.name,
                            drug2=None,
                            interaction_type="age-related",
                            severity="moderate",
                            description=f"Elderly patient (age {patient_context.age}). {medicine.name} may require dosage adjustment.",
                            recommendation="Start with low dose and titrate slowly. Monitor for adverse effects.",
                            source="geriatric_dosing_guidelines"
                        ))
                
                if patient_context.age < 18:  # Pediatric
                    if medicine.name.lower() in self.dosage_adjustments.get("pediatric", []):
                        concerns.append(DrugInteraction(
                            drug1=medicine.name,
                            drug2=None,
                            interaction_type="age-related",
                            severity="severe",
                            description=f"Pediatric patient (age {patient_context.age}). {medicine.name} dosing must be weight-based.",
                            recommendation=f"Calculate dose based on weight ({patient_context.weight_kg}kg). Verify pediatric dosing guidelines.",
                            source="pediatric_dosing_guidelines"
                        ))
        
        return concerns
    
    def _check_pair(self, drug1: str, drug2: str) -> Optional[DrugInteraction]:
        """Check if two drugs interact."""
        # Normalize drug names
        d1 = drug1.lower().strip()
        d2 = drug2.lower().strip()
        
        # Check both directions
        key1 = f"{d1}|{d2}"
        key2 = f"{d2}|{d1}"
        
        interaction_data = self.interaction_database.get(key1) or self.interaction_database.get(key2)
        
        if interaction_data:
            return DrugInteraction(
                drug1=drug1,
                drug2=drug2,
                interaction_type="drug-drug",
                severity=interaction_data["severity"],
                description=interaction_data["description"],
                recommendation=interaction_data["recommendation"],
                source=interaction_data.get("source", "clinical_database")
            )
        
        return None
    
    def _check_disease_contraindication(
        self,
        medicine: str,
        condition: str
    ) -> Optional[DrugInteraction]:
        """Check if medicine is contraindicated for condition."""
        med = medicine.lower().strip()
        cond = condition.lower().strip()
        
        key = f"{med}|{cond}"
        contraindication = self.disease_contraindications.get(key)
        
        if contraindication:
            return DrugInteraction(
                drug1=medicine,
                drug2=None,
                interaction_type="drug-disease",
                severity=contraindication["severity"],
                description=f"{medicine} is contraindicated/cautioned in {condition}. {contraindication['description']}",
                recommendation=contraindication["recommendation"],
                source="disease_contraindications"
            )
        
        return None
    
    def _is_allergic(self, medicine: str, allergy: str) -> bool:
        """Check if medicine contains allergen."""
        med = medicine.lower().strip()
        allergen = allergy.lower().strip()
        
        # Direct match
        if allergen in med:
            return True
        
        # Check drug class (e.g., Amoxicillin is a penicillin)
        drug_classes = {
            "penicillin": ["amoxicillin", "ampicillin", "penicillin", "amoxyclav"],
            "sulfa": ["sulfamethoxazole", "trimethoprim", "sulfasalazine"],
            "nsaid": ["aspirin", "ibuprofen", "diclofenac", "naproxen"],
        }
        
        for drug_class, members in drug_classes.items():
            if drug_class in allergen:
                if any(member in med for member in members):
                    return True
        
        return False
    
    def _load_interaction_database(self) -> Dict:
        """
        Load drug-drug interaction database.
        
        In production, this would come from DrugBank API or similar.
        For now, using common known interactions.
        """
        return {
            # NSAIDs interactions
            "aspirin|ibuprofen": {
                "severity": "moderate",
                "description": "Concurrent use of multiple NSAIDs increases risk of GI bleeding and ulceration",
                "recommendation": "Avoid concurrent use. Choose one NSAID. If both needed, add PPI for GI protection.",
                "source": "FDA_DrugInteractions"
            },
            "aspirin|warfarin": {
                "severity": "severe",
                "description": "Both drugs affect coagulation. Significantly increased bleeding risk.",
                "recommendation": "Monitor INR closely. Consider reducing warfarin dose. Watch for bleeding signs.",
                "source": "FDA_DrugInteractions"
            },
            
            # Digoxin interactions
            "digoxin|amiodarone": {
                "severity": "severe",
                "description": "Amiodarone increases digoxin levels significantly, risk of toxicity",
                "recommendation": "Reduce digoxin dose by 50%. Monitor digoxin levels and heart rate.",
                "source": "DrugBank"
            },
            "digoxin|verapamil": {
                "severity": "moderate",
                "description": "Verapamil increases digoxin concentration",
                "recommendation": "Monitor digoxin levels. May need dose reduction.",
                "source": "DrugBank"
            },
            
            # Antibiotic interactions
            "azithromycin|warfarin": {
                "severity": "moderate",
                "description": "Azithromycin may enhance anticoagulant effect of warfarin",
                "recommendation": "Monitor INR more frequently during and after azithromycin course.",
                "source": "Clinical_Studies"
            },
            
            # Diabetes medication interactions
            "metformin|alcohol": {
                "severity": "moderate",
                "description": "Alcohol increases risk of lactic acidosis with metformin",
                "recommendation": "Avoid excessive alcohol consumption. Limit to 1 drink/day.",
                "source": "AIIMS_Guidelines"
            },
            
            # Statin interactions
            "atorvastatin|gemfibrozil": {
                "severity": "severe",
                "description": "Increased risk of rhabdomyolysis (muscle breakdown)",
                "recommendation": "Avoid combination. If necessary, use lowest statin dose and monitor CK levels.",
                "source": "FDA_Warning"
            },
            
            # Add more common interactions here
        }
    
    def _load_disease_contraindications(self) -> Dict:
        """Load drug-disease contraindications."""
        return {
            # NSAIDs and kidney disease
            "ibuprofen|chronic kidney disease": {
                "severity": "moderate",
                "description": "NSAIDs can worsen renal function",
                "recommendation": "Use lowest possible dose. Monitor creatinine. Consider alternative pain relief."
            },
            "ibuprofen|renal insufficiency": {
                "severity": "severe",
                "description": "NSAIDs can cause acute kidney injury in renal insufficiency",
                "recommendation": "Avoid if possible. If necessary, use short-term only with close monitoring."
            },
            
            # Beta-blockers and asthma
            "propranolol|asthma": {
                "severity": "contraindicated",
                "description": "Non-selective beta-blockers can cause bronchospasm",
                "recommendation": "Contraindicated. Use cardioselective beta-blocker if needed, or alternative."
            },
            
            # Metformin and renal disease
            "metformin|chronic kidney disease": {
                "severity": "severe",
                "description": "Metformin accumulates in renal impairment, risk of lactic acidosis",
                "recommendation": "Check eGFR. Contraindicated if eGFR < 30. Reduce dose if eGFR 30-45."
            },
            
            # Glitazones and heart failure
            "pioglitazone|heart failure": {
                "severity": "contraindicated",
                "description": "Thiazolidinediones cause fluid retention, worsen heart failure",
                "recommendation": "Contraindicated. Choose alternative diabetes medication."
            },
            
            # Add more contraindications
        }
    
    def _load_dosage_adjustments(self) -> Dict:
        """Load medicines requiring dosage adjustment."""
        return {
            "renal": [
                "metformin", "digoxin", "gabapentin", "acyclovir", "enoxaparin",
                "ciprofloxacin", "levofloxacin", "atenolol", "ranitidine"
            ],
            "elderly": [
                "benzodiazepines", "anticholinergics", "nsaids", "opioids",
                "digoxin", "warfarin", "antipsychotics"
            ],
            "pediatric": [
                "all_medications"  # Most meds need weight-based dosing in children
            ]
        }


# Singleton instance
_drug_checker = None

def get_drug_interaction_checker() -> DrugInteractionChecker:
    """Get or create drug interaction checker singleton."""
    global _drug_checker
    if _drug_checker is None:
        _drug_checker = DrugInteractionChecker()
    return _drug_checker
