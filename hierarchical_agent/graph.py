"""
Unified Hierarchical Agent Graph — Single graph with conditional deep reasoning.

Architecture:
  START ─┬─► risk_router ──► final_barrier
         └─► planner ──┬─► batch_search → join → distiller → final_barrier
                       ├─► wellness_worker → join → ...
                       └─► final_barrier (non-medical/greeting)
                                │
                      route_final_synthesis
                       ├─► synthesizer_fast ──► quality_monitor ──┐
                       └─► synthesizer_deep ──► quality_monitor ──┤
                                                                  │
                                          route_after_quality_monitor
                                          ├─► (no deep) → memory_extractor → END
                                          └─► (deep)   → triage ──┐
                                                   ├─► interview (interrupt loop)
                                                   └─► diagnosis → memory_extractor → END

Persistent Memory:
  Uses FirestoreCheckpointSaver for LangGraph checkpoints (cloud-native, Agent Engine ready).
  Patient EHR memory stored in Cloud Firestore (patient_profiles collection).
"""

import sys
import asyncio
import os

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

import operator

from langgraph.graph import StateGraph, START, END
from hierarchical_agent.firestore_checkpointer import get_firestore_checkpointer

from hierarchical_agent.state import AgentState
from hierarchical_agent.risk_router import risk_router_node
from hierarchical_agent.planner import planner_node
from hierarchical_agent.workers.search_worker import execute_batch_search_node
from hierarchical_agent.workers.wellness_worker import wellness_worker_node
from hierarchical_agent.distiller import distiller_node
from hierarchical_agent.synthesizer_fast import synthesizer_fast_node
from hierarchical_agent.synthesizer import synthesizer_node
from hierarchical_agent.curemate_memory import (
    graph_memory_extractor_node,
    graph_state_cleaner_node,
    should_clean_graph_state,
)
from hierarchical_agent.response_quality_monitor import response_quality_monitor_node
from hierarchical_agent.deep_reasoner import (
    triage_node,
    interview_node,
    diagnosis_node,
    route_after_triage,
    route_after_interview,
)
from hierarchical_agent.hybrid_medical_search import hybrid_medical_search_node
from hierarchical_agent.proactive_monitor import proactive_monitor_node

# ── Firestore Checkpointer ───────────────────────────────────────────────────
# DB_PATH kept for backward-compat with any remaining test scripts
DB_PATH = os.path.join(os.path.dirname(__file__), "checkpoints.db")


# ── Early Exit for Non-Medical and Greetings ──────────────────────────────────
def route_after_planner(state: AgentState) -> str:
    """
    Route after planner node determines query type:
    1. If is_non_medical  → skip to final_barrier
    2. If is_greeting     → skip to final_barrier
    3. If is_wellness     → route to wellness_worker
    4. If no search_queries → skip to final_barrier
    5. Otherwise          → medical query → hybrid_search (new hybrid system)
    """
    is_non_medical = state.get("is_non_medical", False)
    is_greeting = state.get("is_greeting", False)
    is_wellness = state.get("is_wellness", False)
    queries = state.get("search_queries", [])
    
    if is_non_medical:
        print("!!! ROUTER: Non-medical query detected -> Skipping search, routing to final_barrier")
        return "final_barrier"
    
    if is_greeting or len(queries) == 0:
        print("!!! ROUTER: Greeting or simple factual query (no search needed) -> routing to final_barrier")
        return "final_barrier"
    
    if is_wellness:
        print(f"!!! ROUTER: Wellness query detected -> Routing to wellness_worker with {len(queries)} queries")
        return "wellness_worker"
    
    print(f"!!! ROUTER: Medical query -> Starting hybrid search with {len(queries)} queries")
    return "hybrid_search"


# ── Research Fan-in ───────────────────────────────────────────────────────────
def join_searches(state: AgentState):
    """Fan-in barrier for search workers."""
    search_results = state.get("search_results", [])
    if search_results:
        print(f"!!! DEBUG !!! ALL SEARCHES COMPLETE -> PROCEEDING TO DISTILL ({len(search_results)} results)")
    else:
        print("!!! DEBUG !!! NO SEARCH RESULTS -> SKIPPING DISTILLER")
    return {}


def route_after_join_searches(state: AgentState) -> str:
    """After searches joined, decide whether to distill or skip."""
    search_results = state.get("search_results", [])
    is_non_medical = state.get("is_non_medical", False)
    is_greeting = state.get("is_greeting", False)
    
    if is_non_medical or is_greeting:
        return "final_barrier"
    if not search_results:
        return "final_barrier"
    
    print(f"  [JOIN] Medical query with {len(search_results)} results — running distiller.")
    return "distiller"


# ── Final Barrier Sync ────────────────────────────────────────────────────────
def final_barrier_node(state: AgentState):
    """Barrier for the two parallel branches (risk_router + research pipeline)."""
    needs_search = state.get("needs_search")
    
    # Reset barrier_count for fresh queries (prevents stale checkpointer accumulation)
    if needs_search is False:
        # This is a simple/greeting query - reset to ensure clean state
        barrier_count = 1
    else:
        barrier_count = state.get("barrier_count", 0) + 1
    
    print(f"!!! DEBUG !!! BRANCH COMPLETE -> SIGNALING BARRIER (count={barrier_count})")
    return {"ready_signals": 1, "barrier_count": barrier_count}


def route_final_synthesis(state: AgentState) -> str:
    """
    Called after each parallel branch finishes.
    Determines whether to synthesize and which synthesizer to use.
    """
    barrier_count = state.get("barrier_count", 0)
    lane = state.get("lane", "safety_check")
    needs_search = state.get("needs_search")

    print(f"!!! DEBUG !!! BARRIER CHECK: barrier_count={barrier_count}, lane={lane}, needs_search={needs_search}")

    # Already synthesized — skip
    if state.get("synthesizer_fast_done") or state.get("synthesizer_deep_done"):
        print("  [SYNTHESIS] Already completed; skipping.")
        return END

    # Planner hasn't finished yet
    if needs_search is None:
        print("  [WAIT] Planner still running...")
        return END

    # Simple / non-medical (no search needed)
    if not needs_search:
        print("  [NO SEARCH] Simple/non-medical query — synthesizing immediately.")
        if lane == "fast_track":
            return "synthesizer_fast"
        return "synthesizer_deep"

    # Medical queries that required web search — must wait for both branches
    if barrier_count < 2:
        print("  [WAIT] Waiting for distiller to finish...")
        return END

    if lane == "fast_track":
        print("  [FAST TRACK] Distiller complete; running fast synthesizer.")
        return "synthesizer_fast"

    print("  [SAFETY CHECK] Running deep synthesizer.")
    return "synthesizer_deep"


# ── Quality Monitor Routing (NEW) ─────────────────────────────────────────────
def route_after_quality_monitor(state: AgentState) -> str:
    """
    After the quality monitor evaluates the response:
    - If activate_deep_env=True and not already completed → route to triage (deep reasoning)
    - Otherwise → proceed to memory_extractor (normal exit)
    """
    activate = state.get("activate_deep_env", False)
    already_done = state.get("deep_reasoning_complete", False)

    if activate and not already_done:
        print("  [QUALITY MONITOR] Deep reasoning activated → routing to triage for clinical interview.")
        return "triage"

    print("  [QUALITY MONITOR] Response sufficient → proceeding to memory pipeline.")
    return "memory_extractor"


# ── Build the unified graph builder ──────────────────────────────────────────
def get_graph_builder() -> StateGraph:
    """
    Build the complete unified graph with:
    1. Fast pipeline (planner → search → distiller → synthesizer)
    2. Deep reasoning (triage → interview → diagnosis) — conditional after quality_monitor
    3. SQLite persistent checkpointer

    Returns a compiled graph with persistent checkpoints.
    """
    workflow = StateGraph(AgentState)

    # ── 1. Add All Nodes ──────────────────────────────────────────────────
    # Fast pipeline nodes
    workflow.add_node("risk_router",        risk_router_node)
    workflow.add_node("planner",            planner_node)
    workflow.add_node("batch_search",       execute_batch_search_node)
    workflow.add_node("hybrid_search",      hybrid_medical_search_node)
    workflow.add_node("wellness_worker",    wellness_worker_node)
    workflow.add_node("join_searches",      join_searches)
    workflow.add_node("distiller",          distiller_node)
    workflow.add_node("final_barrier",      final_barrier_node)
    workflow.add_node("synthesizer_fast",   synthesizer_fast_node)
    workflow.add_node("synthesizer_deep",   synthesizer_node)
    workflow.add_node("quality_monitor",    response_quality_monitor_node)
    workflow.add_node("proactive_monitor",  proactive_monitor_node)

    # Deep reasoning nodes (embedded in the same graph)
    workflow.add_node("triage",             triage_node)
    workflow.add_node("interview",          interview_node)
    workflow.add_node("diagnosis",          diagnosis_node)

    # Memory pipeline nodes
    workflow.add_node("memory_extractor",   graph_memory_extractor_node)
    workflow.add_node("state_cleaner",      graph_state_cleaner_node)

    # ── 2. Parallel Start ─────────────────────────────────────────────────
    workflow.add_edge(START, "risk_router")
    workflow.add_edge(START, "planner")

    # ── 3. Risk Router → final_barrier ────────────────────────────────────
    workflow.add_edge("risk_router", "final_barrier")

    # ── 4. Research Pipeline (planner → search/wellness → distiller) ──────
    workflow.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "final_barrier":   "final_barrier",
            "wellness_worker": "wellness_worker",
            "hybrid_search":   "hybrid_search",
        }
    )
    workflow.add_edge("hybrid_search",    "join_searches")
    workflow.add_edge("wellness_worker",  "join_searches")
    workflow.add_conditional_edges(
        "join_searches",
        route_after_join_searches,
        {
            "distiller":     "distiller",
            "final_barrier": "final_barrier",
        }
    )
    workflow.add_edge("distiller", "final_barrier")

    # ── 5. Synthesis Decision ─────────────────────────────────────────────
    workflow.add_conditional_edges(
        "final_barrier",
        route_final_synthesis,
        {
            "synthesizer_fast": "synthesizer_fast",
            "synthesizer_deep": "synthesizer_deep",
            END: END
        }
    )

    # ── 6. Post-Synthesis: Quality Monitor ────────────────────────────────
    workflow.add_edge("synthesizer_fast", "quality_monitor")
    workflow.add_edge("synthesizer_deep", "quality_monitor")

    # ── 7. Quality Monitor → Deep Reasoning OR Proactive Monitor ────────────
    workflow.add_conditional_edges(
        "quality_monitor",
        route_after_quality_monitor,
        {
            "triage":            "triage",
            "proactive_monitor": "proactive_monitor",
            "memory_extractor":  "memory_extractor",
        }
    )

    # ── 8. Deep Reasoning: Triage → Interview/Diagnosis ───────────────────
    workflow.add_conditional_edges(
        "triage",
        route_after_triage,
        {
            "diagnosis": "diagnosis",
            "interview": "interview",
        }
    )
    workflow.add_conditional_edges(
        "interview",
        route_after_interview,
        {
            "diagnosis": "diagnosis",
            "interview": "interview",
        }
    )
    # ── 9. Deep Diagnosis → Proactive Monitor ────────────────────────────
    workflow.add_edge("diagnosis", "proactive_monitor")

    # ── 10. Proactive Monitor → Memory Pipeline ───────────────────────────
    workflow.add_edge("proactive_monitor", "memory_extractor")

    # ── 11. Memory Pipeline → END ─────────────────────────────────────────
    workflow.add_conditional_edges(
        "memory_extractor",
        should_clean_graph_state,
        {
            "state_cleaner": "state_cleaner",
            "__end__":       END,
        }
    )
    workflow.add_edge("state_cleaner", END)

    # ── 11. Return instead of Compile ───────────────────────────────────────
    return workflow


# ── LangGraph API Compatibility ───────────────────────────────────────────────
# Alias for LangGraph API which expects 'build_graph' function
build_graph = get_graph_builder
