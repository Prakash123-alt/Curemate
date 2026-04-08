"""
Sister Nani — Smart Router + Multi-Level Reasoning LangGraph Pipeline.

Architecture (per Miro architecture diagram):
  ┌─────────────────────────────────────────────────────────────────────┐
  │  User / Patient                                                     │
  │    ↓ (WhatsApp / Web UI)                                            │
  │  FastAPI Gateway & WebSockets                                       │
  │    ↓ Input Parsing                                                  │
  │  ┌───────────────── Phase 1: Ingestion & Vision ───────────────┐   │
  │  │  Smart Router (LLM + guardrails)                             │   │
  │  │    ├─ Medicine Photo → Prescription OCR (Gemini Vision)      │   │
  │  │    ├─ Food Photo → Nutritionist AI (Gemini Flash)            │   │
  │  │    └─ Text Query → Triage Node (Gemini Flash)                │   │
  │  └─────────────────────────────────────────────────────────────┘   │
  │                                                                     │
  │  Triage Routes:                                                     │
  │    L1: Casual/Greeting → L1 Persona Node → Safe Advice → END       │
  │    L2: Simple Clinical → Core Reasoning → L2 Clinical Reasoning     │
  │         → Human Verification Loop (Wait for Confirm)                │
  │         → Persona Synthesizer → Guardrail Grader                    │
  │    L3: Complex/High-Risk → Core Reasoning → RAT Engine              │
  │         → Persona Synthesizer → Guardrail Grader                    │
  │                                                                     │
  │  Guardrail Grader / Hallucination Check:                           │
  │    ├─ PASS → Citation Grader (L3) / Memory Writer → END            │
  │    └─ Issue Found → Deep Clinical Brain (DeepSeek R1 RAT Loop)     │
  │                     → Persona Synthesizer → Guardrail (retry)       │
  │                                                                     │
  │  Core Reasoning Engine:                                            │
  │    Context Retrieval (History & Memory)                             │
  │    → AIIMS Guidelines (pgvector RAG)                                │
  │    → Need Web Data? → Researcher Node (DuckDuckGo)                 │
  │    → Clinical Logic Engine                                          │
  └─────────────────────────────────────────────────────────────────────┘
"""
import asyncio
import sys

# psycopg3 requires SelectorEventLoop on Windows (ProactorEventLoop not supported)
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

from langgraph.graph import START, END, StateGraph
from medical_ai_agent.state import AgentState

# Phase 1: Smart Router (Ingestion & Vision + Pre-processing Guardrails)
from medical_ai_agent.nodes.smart_router import smart_router_node

# Layer 1: Smart L1 Parallel Nodes (Currently reserved for future complex L1 use cases)
# The default Casual L1 path now uses triage_and_respond_node directly.
from medical_ai_agent.nodes.triage import triage_node, triage_and_respond_node
from medical_ai_agent.nodes.ingestion import ocr_extraction_node, verification_loop_node

# Layer 2: Clinical Brain
from medical_ai_agent.nodes.clinical_brain import (
    context_retrieval_node,
    context_retrieval_fast_node,
    aiims_rag_node,
    search_decision_node,
    reasoning_node,
    l2_reasoning_node,
    symptom_clarifier_node,
    differential_diagnosis_node,
)
from langgraph.checkpoint.memory import MemorySaver

# Layer 2: Research & Grading
from medical_ai_agent.nodes.research_nodes import researcher_node

# Layer 3: RAT Reasoning
from medical_ai_agent.nodes.rat_node import rat_reasoning_node
from medical_ai_agent.nodes.provisional_responder_node import provisional_responder_node

# Layer 3: Persona Synthesizer (clinical → Sister Nani voice)
from medical_ai_agent.nodes.persona_synthesizer import persona_synthesizer_node

# Layer 3: L1 Persona (casual/greeting only)
from medical_ai_agent.nodes.communicator import persona_node
from medical_ai_agent.nodes.safety import (
    human_in_the_loop_node, guardrail_grader_node, ddi_checker_node,
    citation_grader_node,
)

# Phase 10: Diet & Escalation
from medical_ai_agent.nodes.nutritionist import food_vision_node

# Phase 11: Context Optimization
from medical_ai_agent.nodes.summarizer import summarizer_node

# NEW: Vitals / Lab interpreter (regex-based, no LLM)
from medical_ai_agent.nodes.vitals_node import vitals_parser_node, needs_vitals_parse

# NEW: Memory write-back (persists per-turn facts to semantic_memory)
from medical_ai_agent.nodes.memory_node import memory_writer_node

from medical_ai_agent.config import config


# ============================================================
# ROUTING FUNCTIONS
# ============================================================

def route_from_start(state: AgentState) -> str:
    """Entry point router: bypass summarizer when chat history is short.
    This avoids a Gemini LLM call on every request (saves 100-300ms for fresh/short sessions).
    """
    chat_history = state.get("chat_history", [])
    if len(chat_history) > config.MAX_HISTORY_LENGTH:
        return "summarizer"  # Long history — needs compression
    # Short history: skip summarizer, go straight to Smart Router
    return "smart_router"


def route_after_smart_router(state: AgentState) -> str:
    """Route from Smart Router based on its classification decision.
    
    Per diagram:
      Smart Router → Medicine Photo → Prescription OCR (Gemini Vision)
      Smart Router → Food Photo → Nutritionist AI (Gemini Flash)
      Smart Router → Text Query → Triage Node (Gemini Flash)
    
    If guardrail blocked the input (self-harm, injection, toxic), go straight to END.
    """
    # Guardrail blocked → final_message is already set, go to END
    if state.get("guardrail_blocked"):
        print("   Smart Router: Input blocked by guardrail → END")
        return END

    decision = state.get("router_decision", "text_query")
    
    if decision == "food_photo":
        return "nutritionist"
    elif decision == "medicine_photo":
        return "ocr_extraction"
    else:
        # Check vitals before triage (regex-based, zero LLM overhead)
        user_input = state.get("user_input") or ""
        if user_input and needs_vitals_parse(user_input):
            print("   Vitals/Lab pattern detected — routing to vitals_parser.")
            return "vitals_parser"
        
        # Phase 4: Active Session Bypass
        assessment = state.get("clinical_assessment")
        if assessment and hasattr(assessment, "requires_more_info") and assessment.requires_more_info:
            print("   Active Session Follow-Up Detected. Bypassing Triage...")
            return "context_retrieval"
        
        return "triage"


def route_after_persona(state: AgentState) -> str:
    """L1 Persona routing: skip guardrail entirely for L1 casual (no clinical content to audit)."""
    assessment = state.get("clinical_assessment")
    triage_level = state.get("triage_level", 1)
    
    # L1 with no clinical assessment — guardrail has nothing to check. Skip to memory_writer.
    if triage_level == 1 and not assessment:
        print("   ⚡ L1 fast-exit: skipping guardrail_grader (no clinical content).")
        return "memory_writer"
    
    if assessment and hasattr(assessment, "requires_more_info") and assessment.requires_more_info:
        print("   Fast Clarification: Bypassing Guardrail Grader for speed.")
        return END
    return "guardrail_grader"


def route_after_persona_synthesizer(state: AgentState) -> str:
    """Persona Synthesizer always goes to Guardrail Grader (per diagram: Final Audit)."""
    assessment = state.get("clinical_assessment")
    if assessment and hasattr(assessment, "requires_more_info") and assessment.requires_more_info:
        print("   Follow-up question: skipping guardrail for speed.")
        return END
    return "guardrail_grader"


def route_after_triage(state: AgentState) -> list[str] | str:
    """3-level triage routing with Smart L1 sub-routing.
    
    Per diagram:
      L1: Casual/Greeting → L1 Persona Node → Safe Advice
      L2: Simple Clinical → context_retrieval (Core Reasoning Engine)
      L3: Complex/High-Risk → context_retrieval (Core Reasoning Engine)
      Emergency → Human Verification Loop
    """
    level = state.get("triage_level", 3)

    # Emergency override → human review
    if state.get("needs_human_review"):
        return "human_in_the_loop"
    
    # Symptom Clarification Interview
    if state.get("requires_symptom_clarification"):
        print("   Routing to Symptom Clarification interview...")
        return "symptom_clarifier"

    if level == 1:
        # L1: Fast Path → L1 Persona Node (per diagram)
        return "persona"
        
    elif level == 2:
        # L2: Midrange Clinical → Core Reasoning Engine
        return "context_retrieval"
    else:
        # L3: Complex/High-Risk → Instantly emit Provisional Wait message, then Core Reasoning
        return "provisional_responder"


def route_after_l2(state: AgentState):
    """
    Decides if L2 reasoning should escalate to L3 (DeepSeek).
    Per diagram: L2 can route to Human Verification Loop.
    """
    assessment = state.get("clinical_assessment")
    if assessment and getattr(assessment, "is_escalation_required", False):
        print("   L2 detected COMPLEXITY - Escalating to L3 reasoning path...")
        return "context_retrieval"
    
    # If needs human review (safety concerns), route to HITL
    if assessment and getattr(assessment, "needs_human_review", False):
        print("   L2 safety concern — routing to Human Verification Loop...")
        return "human_in_the_loop"
    
    return "persona_synthesizer"


def route_after_vitals(state: AgentState) -> str:
    """After vitals_parser: critical readings → HITL; else → triage for full context-aware reply."""
    if state.get("needs_human_review"):
        return "human_in_the_loop"
    return "triage"


def route_after_rat(state: AgentState) -> str:
    """RAT confidence gate: low confidence → HITL for pharmacist review; else → persona synthesizer."""
    rat_result = state.get("rat_result")
    confidence = state.get("rat_confidence", 1.0)
    if isinstance(rat_result, dict):
        confidence = float(rat_result.get("confidence", confidence))
    if confidence < config.RAT_CONFIDENCE_THRESHOLD:
        print(f"   RAT confidence {confidence:.2f} < {config.RAT_CONFIDENCE_THRESHOLD} — escalating to HITL")
        return "human_in_the_loop"
    return "persona_synthesizer"


def route_after_guardrail(state: AgentState) -> str:
    """
    Guardrail Grader routing (per diagram):
      - PASS → citation_grader (L3) or memory_writer (L1/L2)
      - Issue Found (HIGH severity) → Deep Clinical Brain (RAT Loop) for re-analysis
      - Issue Found (MEDIUM/LOW or max retries) → corrected message → memory_writer
    """
    hallucination_grade = state.get("hallucination_grade", "PASS")
    triage_level = state.get("triage_level", 1)
    
    # HIGH severity issue → route to RAT for deep re-analysis (per diagram: Issue Found → Deep Clinical Brain)
    if hallucination_grade == "FAIL_HIGH":
        print("   Guardrail → Deep Clinical Brain (RAT) for re-analysis")
        return "rat_reasoning"
    
    # PASS or corrected → continue normal flow
    if triage_level >= 3:
        return "citation_grader"
    return "memory_writer"


def route_after_ocr(state: AgentState) -> str:
    """OCR always goes to verification (per diagram: Human Verification Loop → Wait for Confirm)."""
    return "verification"


def route_after_search_decision(state: AgentState) -> str:
    """Route based on Gemini's search decision and Triage Level.
    
    Per diagram (Core Reasoning Engine):
      Need Web Data? → Execute Search → Researcher Node (DuckDuckGo)
      Need Web Data? → Synthesize → Clinical Logic Engine (L2/L3 reasoning)
    """
    if state.get("requires_research"):
        return "researcher"
    
    # If research is finished, choose reasoning engine based on triage level
    level = state.get("triage_level", 3)
    if level == 2:
        return "l2_reasoning"
    # L3: Use RAT engine (Retrieval-Augmented Thinking) for deep chain-of-thought
    return "rat_reasoning"

# ============================================================
# GRAPH BUILDER
# ============================================================

def build_graph(checkpointer=None):
    """Builds and compiles the Smart Router + Multi-Level Reasoning StateGraph.

    Architecture per Miro diagram:
      START → [summarizer?] → smart_router → routing based on input type
      
      Smart Router routes:
        - Medicine Photo → ocr_extraction → verification → END
        - Food Photo → nutritionist → persona_synthesizer → guardrail → memory_writer → END
        - Text Query → triage → L1/L2/L3 paths
        - Guardrail Blocked → END (self-harm, injection, toxic)
      
      Triage routes:
        - L1 → persona (L1 Persona Node) → guardrail → memory_writer → END
        - L2 → context_retrieval → ddi → rag → ddx → search → l2_reasoning → persona_synthesizer → guardrail
        - L3 → context_retrieval → ddi → rag → ddx → search → rat_reasoning → persona_synthesizer → guardrail
      
      Guardrail Grader:
        - PASS → citation_grader (L3) / memory_writer → END
        - Issue Found (HIGH) → rat_reasoning (Deep Clinical Brain) → persona_synthesizer → guardrail (retry)
        - Issue Found (corrected) → memory_writer → END

    Args:
        checkpointer: Optional LangGraph checkpointer. Defaults to an in-process
            MemorySaver (no persistence across restarts).
    """
    if checkpointer is None:
        checkpointer = MemorySaver()
    workflow = StateGraph(AgentState, config_schema=None)
    
    # ── Phase 1: Smart Router (Ingestion & Vision + Guardrails) ──
    workflow.add_node("smart_router", smart_router_node)

    # ── Context Optimization ──
    workflow.add_node("summarizer", summarizer_node)

    # ── Triage ──
    workflow.add_node("triage", triage_node)

    # ── Vitals & Lab Interpreter ──
    workflow.add_node("vitals_parser", vitals_parser_node)

    # ── Ingestion (OCR) ──
    workflow.add_node("ocr_extraction", ocr_extraction_node)
    workflow.add_node("human_in_the_loop", human_in_the_loop_node)
    workflow.add_node("verification", verification_loop_node)

    # ── Diet Engine ──
    workflow.add_node("nutritionist", food_vision_node)

    # ── L2 Fast Path ──
    workflow.add_node("context_retrieval_fast", context_retrieval_fast_node)

    # ── Core Reasoning Engine (Context → RAG → DDx → Search → Reasoning) ──
    workflow.add_node("context_retrieval", context_retrieval_node)
    workflow.add_node("aiims_rag", aiims_rag_node)
    workflow.add_node("ddx", differential_diagnosis_node)
    workflow.add_node("search_decision", search_decision_node)
    workflow.add_node("l2_reasoning", l2_reasoning_node)
    workflow.add_node("reasoning", reasoning_node)
    workflow.add_node("symptom_clarifier", symptom_clarifier_node)
    workflow.add_node("ddi_checker", ddi_checker_node)

    # ── Research Node (DuckDuckGo / Gemini Search) ──
    workflow.add_node("researcher", researcher_node)

    # ── L3 Deep Reasoning: RAT Engine (DeepSeek R1) ──
    workflow.add_node("provisional_responder", provisional_responder_node)
    workflow.add_node("rat_reasoning", rat_reasoning_node)

    # ── L1 Persona Node (casual/greeting safe advice) ──
    workflow.add_node("persona", persona_node)

    # ── Persona Synthesizer (clinical → Sister Nani voice) ──
    workflow.add_node("persona_synthesizer", persona_synthesizer_node)

    # ── Safety & Guardrails ──
    workflow.add_node("guardrail_grader", guardrail_grader_node)
    workflow.add_node("citation_grader", citation_grader_node)

    # ── Memory Persistence ──
    workflow.add_node("memory_writer", memory_writer_node)

    # ════════════════════════════════════════════════════════════════
    # EDGES — Wired per architecture diagram
    # ════════════════════════════════════════════════════════════════

    # START → Summarizer (if long history) OR Smart Router (default)
    workflow.add_conditional_edges(START, route_from_start, {
        "summarizer":   "summarizer",
        "smart_router": "smart_router",
    })

    # SUMMARIZER → Smart Router (always, after compressing history)
    workflow.add_edge("summarizer", "smart_router")

    # SMART ROUTER → routing based on input classification + guardrails
    workflow.add_conditional_edges("smart_router", route_after_smart_router, {
        "nutritionist":      "nutritionist",
        "ocr_extraction":    "ocr_extraction",
        "triage":            "triage",
        "context_retrieval": "context_retrieval",
        "vitals_parser":     "vitals_parser",
        END:                 END,  # Guardrail blocked → direct END
    })

    # VITALS PARSER → HITL (critical) or triage (informational)
    workflow.add_conditional_edges("vitals_parser", route_after_vitals, {
        "human_in_the_loop": "human_in_the_loop",
        "triage":            "triage",
    })

    # TRIAGE → L1 (persona) / L2+L3 (context_retrieval) / Emergency (HITL)
    workflow.add_conditional_edges("triage", route_after_triage, {
        "context_retrieval_fast": "context_retrieval_fast",
        "context_retrieval":     "context_retrieval",
        "human_in_the_loop":     "human_in_the_loop",
        "symptom_clarifier":     "symptom_clarifier",
        "persona":               "persona",           # L1 → L1 Persona Node
        "provisional_responder": "provisional_responder", # L3 → Provisional Wait
    })

    # OCR → verification → END (Human Verification Loop: Wait for Confirm)
    workflow.add_conditional_edges("ocr_extraction", route_after_ocr, {
        "verification": "verification",
    })
    workflow.add_edge("verification", END)

    # L2 Fast Path → Persona Synthesizer (not raw persona for clinical)
    workflow.add_edge("context_retrieval_fast", "persona_synthesizer")

    # Provisional Wait Message goes STRAIGHT to Context Retrieval to begin heavy analysis
    workflow.add_edge("provisional_responder", "context_retrieval")

    # ── Core Reasoning Engine Pipeline ──
    # Context Retrieval → DDI Checker → AIIMS RAG → DDx → Search Decision
    workflow.add_edge("context_retrieval", "ddi_checker")
    workflow.add_edge("ddi_checker", "aiims_rag")
    workflow.add_edge("aiims_rag", "ddx")
    workflow.add_edge("ddx", "search_decision")

    # Search Decision → Researcher (loop) / L2 Reasoning / RAT Reasoning
    workflow.add_conditional_edges("search_decision", route_after_search_decision, {
        "researcher":            "researcher",
        "l2_reasoning":          "l2_reasoning",
        "rat_reasoning":         "rat_reasoning",
        "provisional_responder": "rat_reasoning", # LEGACY FALLBACK for corrupted checkpoints
    })
    
    # Researcher → back to search decision (loop with max iterations)
    workflow.add_edge("researcher", "search_decision")

    # L2 Reasoning → escalate to L3 / HITL / Persona Synthesizer
    workflow.add_conditional_edges("l2_reasoning", route_after_l2, {
        "context_retrieval":   "context_retrieval",     # Escalate to L3
        "human_in_the_loop":   "human_in_the_loop",     # Safety concern
        "persona_synthesizer": "persona_synthesizer",    # Normal L2 output
    })

    # RAT Reasoning → confidence gate → HITL (low confidence) or Persona Synthesizer
    workflow.add_conditional_edges("rat_reasoning", route_after_rat, {
        "human_in_the_loop":   "human_in_the_loop",
        "persona_synthesizer": "persona_synthesizer",
    })

    # Fallback reasoning → Persona Synthesizer
    workflow.add_edge("reasoning", "persona_synthesizer")

    # Nutritionist → Persona Synthesizer (not raw persona)
    workflow.add_edge("nutritionist", "persona_synthesizer")

    # Symptom Clarifier → END (waits for next user message)
    workflow.add_edge("symptom_clarifier", END)
    
    # ── L1 Persona Node (casual/greeting) → Guardrail → END ──
    workflow.add_conditional_edges("persona", route_after_persona, {
        "guardrail_grader": "guardrail_grader",
        "memory_writer":    "memory_writer",    # L1 fast-exit: skip guardrail
        END: END,
    })

    # ── Persona Synthesizer (clinical) → Guardrail Grader (Final Audit) ──
    workflow.add_conditional_edges("persona_synthesizer", route_after_persona_synthesizer, {
        "guardrail_grader": "guardrail_grader",
        END: END,
    })

    # ── Guardrail Grader routing (per diagram) ──
    # PASS → citation_grader (L3) / memory_writer (L1/L2)
    # FAIL_HIGH → rat_reasoning (Deep Clinical Brain re-analysis loop)
    # FAIL_CORRECTED → memory_writer
    workflow.add_conditional_edges("guardrail_grader", route_after_guardrail, {
        "citation_grader": "citation_grader",
        "memory_writer":   "memory_writer",
        "rat_reasoning":   "rat_reasoning",    # Issue Found → Deep Clinical Brain (per diagram)
        "provisional_responder": "rat_reasoning", # LEGACY FALLBACK for corrupted checkpoints
    })

    # Citation grader → memory writer → END
    workflow.add_edge("citation_grader", "memory_writer")
    workflow.add_edge("memory_writer", END)

    # Human In The Loop → END (emergency escalation)
    workflow.add_edge("human_in_the_loop", END)

    app = workflow.compile(
        checkpointer=checkpointer
    )
    app.name = "SisterNani"

    return app


async def build_graph_with_postgres():
    """
    Async factory: builds the graph with a PostgreSQL-backed checkpointer.
    Conversation history persists across Cloud Run instances and cold-starts.

    Uses AsyncPostgresSaver with a direct psycopg async connection.
    For production, wrap in a context manager or pass the connection via
    `AsyncConnectionPool` in your FastAPI lifespan handler.

    Usage:
        app, conn = await build_graph_with_postgres()
        # use app for ainvoke() calls
        # On shutdown: await conn.close()

    Returns:
        (app, conn)  —  call `await conn.close()` when shutting down.
    """
    from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
    import psycopg

    pg_conn_str = config.PG_URI
    print(f"Connecting PostgreSQL checkpointer to: {pg_conn_str[:40]}...")

    conn = await psycopg.AsyncConnection.connect(pg_conn_str, autocommit=True)
    checkpointer = AsyncPostgresSaver(conn)
    await checkpointer.setup()   # creates checkpoint tables (idempotent)

    app = build_graph(checkpointer=checkpointer)
    print("✅ PostgreSQL checkpointer ready. Sessions persist across restarts.")
    return app, conn
