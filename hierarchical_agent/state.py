import operator
from typing import Annotated, Sequence, TypedDict, List
from langchain_core.messages import BaseMessage

class AgentState(TypedDict, total=False):
    """Unified state for the hierarchical agent — includes both fast pipeline
    and deep reasoning interview/diagnosis fields in a single graph."""

    # ── Core ──────────────────────────────────────────────────────────────
    query: str                      # The original user query
    messages: Annotated[Sequence[BaseMessage], operator.add]

    # ── Three-Lane Routing ────────────────────────────────────────────────
    lane: str                       # "fast_track" | "safety_check" | "deep_reasoning"
    lane_reason: str                # Why the router chose this lane

    # ── Search / Research Pipeline ────────────────────────────────────────
    search_queries: List[str]
    search_results: List[str]
    needs_search: bool              # None = planner hasn't finished; True/False
    
    # ── Hybrid Search Enhancement ─────────────────────────────────────────
    hybrid_search_metadata: List[dict]  # Detailed search result metadata
    search_type_detected: str           # 'general', 'drug_interaction', 'fda_alert', 'pubmed'
    
    # ── Proactive Monitoring ──────────────────────────────────────────────
    follow_up_needed: bool          # Flag for proactive check-in
    follow_up_reason: str           # Why we need to check back
    follow_up_time: str             # ISO timestamp for scheduled follow-up

    # ── Barrier Sync ──────────────────────────────────────────────────────
    ready_signals: Annotated[int, operator.add]
    barrier_count: int
    synthesizer_fast_done: bool
    synthesizer_deep_done: bool

    # ── Final Response ────────────────────────────────────────────────────
    final_response: str
    final_message: str              # Alias for web UI / API
    physician_sbar: str             # Professional clinical summary for doctors

    # ── Query Classification ──────────────────────────────────────────────
    is_non_medical: bool
    non_medical_message: str
    is_greeting: bool
    is_wellness: bool
    wellness_results: List[str]

    # ── Patient Memory ────────────────────────────────────────────────────
    user_id: str                    # Patient identifier (phone number)
    active_symptoms: List[str]
    retrieved_patient_context: str  # Pulled LTM profile

    # ── Deep Reasoning (unified in-graph interview + diagnosis) ──────────
    activate_deep_env: bool         # Set by quality_monitor → routes to triage
    quality_monitor_reason: str     # Why quality monitor activated deep reasoning
    deep_reasoning_complete: bool   # True after diagnosis — prevents re-trigger
    interview_complete: bool        # True when interview phase is done
    interview_turn: int             # Which round of questioning (max 3)
    deep_reasoning_history: Annotated[List[str], operator.add]
    clarification_questions: Annotated[List[str], operator.add]
    cot_reasoning: str              # Internal CoT reasoning (logged, not shown)
    needs_deep_reasoning: bool      # Legacy compat
    
    # ── Diagnosis Confidence Scoring (NEW) ─────────────────────────────────
    diagnosis_confidence: dict      # {overall_score, data_completeness, clinical_certainty, risk_level}

    # ── Deep Reasoning Environment (standalone REPL — post-diagnosis) ────
    offer_deep_env: bool            # True → offer CLI REPL after diagnosis
