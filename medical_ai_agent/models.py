from typing import List, Optional
from pydantic import BaseModel, Field

class Medicine(BaseModel):
    name: str = Field(description="Name of the medicine")
    strength: Optional[str] = Field(description="Strength of the medicine (e.g., 500mg)", default=None)
    frequency: Optional[str] = Field(description="Frequency of dosage (e.g., 1-0-1 or twice daily)", default=None)
    instructions: Optional[str] = Field(description="Specific instructions (e.g., after meals)", default=None)
    # Logprobs-based confidence score (0.0-1.0) for this medicine extraction
    ocr_confidence: Optional[float] = Field(description="Logprobs-based OCR confidence score (0.0-1.0) for this medicine name", default=None)
    # Anti-hallucination structured context from Serper
    verified_usage: Optional[str] = Field(description="What the medicine is used for", default=None)
    verified_side_effects: Optional[str] = Field(description="Known side effects", default=None)
    verified_source: Optional[str] = Field(description="Source of the verified information", default=None)

class VerifiedMedicineMetadata(BaseModel):
    name: str = Field(description="Cleaned generic or brand name of the drug")
    usage: str = Field(description="What illness or condition this drug treats")
    side_effects: str = Field(description="Notable known side effects")
    source: str = Field(description="Where this information came from (e.g., 'Google Search', '1mg')")

class RoutingDecision(BaseModel):
    is_clinical_query: bool = Field(description="True if the user is describing symptoms, side effects, or asking for medical/clinical advice. False if just chatting.")

class TriageDecision(BaseModel):
    level: int = Field(description="Triage level: 1=Casual/General (greetings, non-medical), 2=Midrange Clinical (records, educational, general facts), 3=Complex/High-Risk (symptoms, advice, emergency)")
    reason: str = Field(description="Brief reason for the triage level classification")
    requires_db_lookup: bool = Field(description="True if the query needs patient database lookup (Level 2 and 3)", default=False)
    is_emergency: bool = Field(description="True if severe life-threatening symptoms detected (chest pain, breathing difficulty, loss of consciousness)", default=False)
    sub_intent: str = Field(
        description="For Level 1 only: 'pure_greeting' if just a greeting/thanks (no factual question), or 'factual_query' if the greeting embeds a health/factual question (e.g. 'Hi, is turmeric good for diabetes?'). Use 'none' for Level 2 and 3.",
        default="none"
    )
    requires_symptom_clarification: bool = Field(
        description="True if the AI needs more information (symptoms, diet, duration, etc.) before a safe assessment can be made.",
        default=False
    )
    clarification_questions: List[str] = Field(
        description="List of specific questions to ask the user to clarify their symptoms or situation.",
        default_factory=list
    )

class PrescriptionExtraction(BaseModel):
    doctor_name: Optional[str] = Field(description="Name of the prescribing doctor", default=None)
    date: Optional[str] = Field(description="Date of the prescription", default=None)
    symptoms: List[str] = Field(description="List of symptoms mentioned", default_factory=list)
    medicines: List[Medicine] = Field(description="List of medicines prescribed", default_factory=list)
    uncertain: bool = Field(description="Set to true if text is illegible or unclear", default=False)
    
class PatientContext(BaseModel):
    patient_id: str
    chronic_conditions: List[str] = Field(default_factory=list)
    allergies: List[str] = Field(default_factory=list)

class ClinicalAssessment(BaseModel):
    risks_identified: List[str] = Field(description="Clinical risks identified based on medicines and context")
    assessment_summary: str = Field(description="Technical summary of the clinical reasoning")
    triage_instructions: str = Field(description="Specific instructions for the patient")
    red_flags: List[str] = Field(description="Emergency triggers identified (e.g., sepsis)", default_factory=list)
    needs_human_review: bool = Field(description="Whether a pharmacist needs to review this Assessment", default=False)
    requires_more_info: bool = Field(description="True if the clinical brain needs more details from the patient before a final assessment can be made.", default=False)
    is_escalation_required: bool = Field(description="True if the L2 model decides this query is too complex or dangerous and must be escalated to Level 3 DeepSeek reasoning.", default=False)
    missing_info_questions: List[str] = Field(description="List of specific questions to ask the patient if requires_more_info is True.", default_factory=list)

class NutritionSuggestion(BaseModel):
    dietary_analysis: str = Field(description="Brief, non-judgmental analysis of the food plate based on the user's chronic conditions.")
    polite_alternative: str = Field(description="A culturally appropriate Indian dietary alternative to suggest for the next meal.")
    physical_micro_task: str = Field(description="A demographic-appropriate, tiny physical activity (e.g. 5 min desk stretches, 10 min indoor walk) to do right now, framed positively.")
    
class SentimentAnalysis(BaseModel):
    is_negative: bool = Field(description="True if the user sounds frustrated, tired, angry, or anxious. False if neutral or positive.")
    sentiment_trigger: Optional[str] = Field(description="The word or phrase that triggered the negative sentiment, or null.", default=None)
