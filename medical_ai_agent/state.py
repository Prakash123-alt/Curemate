from typing import TypedDict, Annotated, Optional, List, Dict, Any
import operator

from langgraph.graph import add_messages
from langchain_core.messages import BaseMessage

from medical_ai_agent.models import PrescriptionExtraction, PatientContext, ClinicalAssessment

class AgentState(TypedDict):
    # LangGraph Studio Chat (required for Chat tab)
    messages: Annotated[list[BaseMessage], add_messages]
    
    # Input
    image_path: Optional[str]
    food_image_path: Optional[str]
    patient_id: str
    session_id: str
    user_input: Optional[str] # Text message from user
    chat_history: List[Dict[str, str]]
    context_summary: str # Condensed summary of long conversations
    long_term_memories: str
    persona_type: str
    engagement_score: int
    user_sentiment: Optional[str]
    weather_context: Optional[str]
    user_language_code: Optional[str] # Detect primary language (e.g., hi-IN)
    time_of_day: Optional[str] # Added for Contextual block
    family_contact_number: Optional[str] # Added for Behavioral triggers
    
    # Layer 1: Triage & Routing
    triage_level: Optional[int] # 1=Casual, 2=Simple Clinical, 3=Complex/High-Risk
    triage_reason: Optional[str] # Why this triage level was chosen
    triage_sub_intent: Optional[str]  # 'pure_greeting', 'factual_query', or 'none'
    requires_symptom_clarification: bool # New: triggers diagnostic cross-questioning
    clarification_questions: List[str] # New: specific questions to ask
    symptoms_clarified: bool # New: tracks if the user has answered the cross-questions
    patient_snapshot: Optional[dict] # Rich patient context from Snapshot SQL
    next_node: Optional[str] # For dynamic intent routing

    # Layer 1: Smart Parallel Context (L1 fast path)
    l1_patient_snapshot: Optional[dict]      # Branch A: DB snapshot (name, meds, conditions)
    l1_memories: Optional[str]               # Branch B: Semantic long-term memories
    l1_reminders: Optional[list]             # Branch C: Medication reminders due today
    l1_search_results: Optional[str]         # Branch D: Google Search Grounding (factual only)
    l1_context: Optional[str]                # Merged: combined context for Smart Persona

    
    # Layer 1: Ingestion (OCR)
    extracted_prescription: Optional[PrescriptionExtraction]
    ocr_confidence: float
    needs_human_review: bool
    prescription_confirmed: bool # User must type 'Verified'
    
    # Layer 2: Clinical Brain (DeepSeek R1 + RAT)
    patient_context: Optional[PatientContext]
    retrieved_guidelines: str # Context from RAG
    clinical_assessment: Optional[ClinicalAssessment]
    requires_research: bool # True if DeepSeek outputs <search> tag
    research_query: Optional[str] # Query extracted from <search> tag
    research_results: Optional[str] # Results from Gemini Flash Google Search
    research_iteration_count: int # Count of research loops to prevent infinite loops
    hallucination_grade: Optional[str] # 'PASS' or 'FAIL' from Hallucination Grader
    
    # Phase 10: Diet Engine
    nutrition_suggestion: Optional[Any]

    # Layer 3: RAT Engine Result (full audit trail from curemate_rat RATEngine)
    rat_result: Optional[Any]  # RATResult dict — contains think_steps, evidence_citations, drug_safety_findings
    rat_confidence: Optional[float]  # Extracted confidence score from RAT result (0.0–1.0)

    # NEW: Vitals & Labs (parsed from user text)
    vitals_detected: Optional[Dict[str, Any]]  # {'bp_systolic': 180, 'bp_diastolic': 110, 'spo2': 94, ...}
    reported_labs: Optional[Dict[str, float]]  # {'creatinine': 3.2, 'hba1c': 9.5, 'glucose': 340, ...}
    critical_lab_flags: List[str]  # Human-readable critical flags (e.g. 'CRITICAL: Creatinine 3.2 mg/dL (CKD danger)')

    # NEW: Differential Diagnosis (DDx node output — ranked list)
    differential_diagnoses: Optional[List[Dict]]  # [{'diagnosis': 'T2DM+Sepsis', 'probability': 0.7, 'evidence': '...'}]

    # NEW: Citation Groundedness score from grader (0.0–1.0)
    groundedness_score: Optional[float]

    # Smart Router (Phase 1: Ingestion & Vision)
    router_decision: Optional[str]  # 'medicine_photo', 'food_photo', 'text_query'
    guardrail_blocked: bool  # True if input was blocked by pre-processing guardrails
    guardrail_reason: Optional[str]  # Why input was blocked (e.g., 'self_harm_detected', 'prompt_injection')
    guardrail_retry_count: int  # Number of times guardrail_grader has re-routed to RAT

    # Provisional Message (Async UX Architecture)
    provisional_message: Optional[str]

    # Layer 3: Communicator
    final_message: str
    
    # Error state / tracking
    errors: Annotated[list[str], operator.add]
