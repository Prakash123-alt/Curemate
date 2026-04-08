"""
Smart L1 Parallel Architecture — Sister Nani

Implements Google AI Search-style parallel retrieval for ALL messages, even simple greetings.

Architecture for L1 queries:
    ┌─ Branch A: DB Snapshot (name, meds, conditions) ──┐
    ├─ Branch B: Semantic Memory (long-term facts) ─────┼→ Merge → Smart Persona
    ├─ Branch C: Reminder Check (meds due today) ───────┤
    └─ Branch D: Google Search Grounding (FACTUAL only) ┘

Sub-triage:
    - "pure_greeting":  Branches A + B + C only (no web search)
    - "factual_query":  All 4 branches including web search
"""
import os
import logging
import json
from datetime import date
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm
from medical_ai_agent.database import get_db_connection
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

PG_URI = config.PG_URI


# ─────────────────────────────────────────────────────────────────────────────
# BRANCH A: DB Snapshot
# ─────────────────────────────────────────────────────────────────────────────

async def l1_db_snapshot_node(state: AgentState) -> dict:
    """
    Branch A — Patient DB Snapshot.
    Fetches name, age, conditions, allergies, and today's medication schedule.
    Runs in parallel with memory + reminder branches.
    """
    print("⚡ [L1-A] DB Snapshot fetching...")
    patient_id = state.get("patient_id")

    snapshot = {
        "first_name": None, "age": None,
        "chronic_conditions": [], "allergies": None, "recent_meds": []
    }

    try:
        async with get_db_connection() as conn:
            row = await conn.fetchrow("""
                SELECT
                    u.first_name, u.age,
                    mp.chronic_conditions, mp.allergies,
                    json_agg(
                        json_build_object(
                            'medicine', mm.brand_name,
                            'time', ms.anchor_event,
                            'streak', ms.current_streak
                        )
                    ) FILTER (WHERE ms.schedule_id IS NOT NULL) as meds
                FROM users u
                LEFT JOIN medical_profiles mp ON u.user_id = mp.user_id
                LEFT JOIN medication_schedules ms ON u.user_id = ms.user_id
                LEFT JOIN medicines_master mm ON ms.medicine_id = mm.medicine_id
                WHERE u.user_id = $1
                GROUP BY u.user_id, mp.profile_id
            """, patient_id)

            if row:
                first_name, age, chronic_json, allergies, meds_json = row['first_name'], row['age'], row['chronic_conditions'], row['allergies'], row['meds']
                snapshot["first_name"] = first_name
                snapshot["age"] = age
                snapshot["chronic_conditions"] = chronic_json if isinstance(chronic_json, list) else []
                snapshot["allergies"] = allergies
                snapshot["recent_meds"] = meds_json or []
                print(f"⚡ [L1-A] Snapshot loaded: {first_name}, age {age}")

    except Exception as e:
        print(f"⚡ [L1-A] DB error (non-fatal): {e}")

    return {"l1_patient_snapshot": snapshot}


# ─────────────────────────────────────────────────────────────────────────────
# BRANCH B: Semantic Memory
# ─────────────────────────────────────────────────────────────────────────────

async def l1_memory_node(state: AgentState) -> dict:
    """
    Branch B — Long-term Semantic Memory.
    Pulls the patient's stored facts (preferences, conditions, past complaints).
    Runs in parallel with DB + reminder branches.
    """
    print("⚡ [L1-B] Semantic memory fetching...")
    patient_id = state.get("patient_id")
    memories_str = "No prior memories."

    try:
        async with get_db_connection() as conn:
            rows = await conn.fetch(
                "SELECT fact_summary FROM semantic_memory WHERE user_id = $1 AND is_active = TRUE ORDER BY importance_score DESC LIMIT 5",
                patient_id
            )

            if rows:
                facts = [row['fact_summary'] for row in rows]
                memories_str = "\n".join([f"- {f}" for f in facts])
                print(f"⚡ [L1-B] Loaded {len(facts)} memories.")

    except Exception as e:
        print(f"⚡ [L1-B] Memory error (non-fatal): {e}")

    return {"l1_memories": memories_str}


# ─────────────────────────────────────────────────────────────────────────────
# BRANCH C: Reminder Check
# ─────────────────────────────────────────────────────────────────────────────

async def l1_reminder_node(state: AgentState) -> dict:
    """
    Branch C — Today's Medication Reminders.
    Checks for any medications the patient needs to take today.
    Runs in parallel with DB + memory branches.
    """
    print("⚡ [L1-C] Reminder check...")
    patient_id = state.get("patient_id")
    reminders = []

    try:
        async with get_db_connection() as conn:
            # Check for scheduled medications and their next due time
            rows = await conn.fetch("""
                SELECT ms.dosage, ms.anchor_event, ms.calculated_time, ms.current_streak
                FROM medication_schedules ms
                WHERE ms.user_id = $1
                ORDER BY ms.calculated_time ASC
                LIMIT 5
            """, patient_id)

            for row in rows:
                dosage, anchor, calc_time, streak = row['dosage'], row['anchor_event'], row['calculated_time'], row['current_streak']
                reminders.append({
                    "medicine": dosage,
                    "time": str(anchor),
                    "calculated_time": str(calc_time) if calc_time else None,
                    "streak": streak or 0
                })

            if reminders:
                print(f"⚡ [L1-C] Found {len(reminders)} medication reminder(s).")
            else:
                print("⚡ [L1-C] No pending reminders.")

    except Exception as e:
        print(f"⚡ [L1-C] Reminder error (non-fatal): {e}")

    return {"l1_reminders": reminders}


# ─────────────────────────────────────────────────────────────────────────────
# BRANCH D: Google Search Grounding (conditional — FACTUAL queries only)
# ─────────────────────────────────────────────────────────────────────────────

async def l1_search_node(state: AgentState) -> dict:
    """
    Branch D — Google Search Grounding via Gemini native tool.
    Only runs for L1-FACTUAL queries (e.g. 'Hi, is turmeric good for diabetes?').
    Uses Gemini 2.5 Flash with built-in Google Search tool for real-time grounding.
    """
    print("⚡ [L1-D] Google Search Grounding (factual query)...")
    user_input = state.get("user_input", "")
    search_results = "No search performed."

    try:
        from google import genai
        from google.genai.types import Tool, GenerateContentConfig, GoogleSearch

        google_api_key = os.getenv("GOOGLE_API_KEY", "")

        if google_api_key.startswith("AQ."):
            client = genai.Client(
                vertexai=True,
                project="fluted-gantry-481004-f7",
                location="us-central1"
            )
        else:
            client = genai.Client(api_key=google_api_key or os.getenv("GEMINI_API_KEY"))

        google_search_tool = Tool(google_search=GoogleSearch())

        response = await client.aio.models.generate_content(
            model="gemini-2.5-flash",
            contents=f"The user sent this message: '{user_input}'\n\nSearch for the health/medical claim or question embedded in this message and return a concise, factual answer in 2-3 sentences. Focus only on the factual question, not the greeting.",
            config=GenerateContentConfig(
                tools=[google_search_tool],
                temperature=0,
                response_modalities=["TEXT"],
            ),
        )

        if response.text:
            search_results = response.text.strip()
            print(f"⚡ [L1-D] Search completed. Result length: {len(search_results)} chars.")
        else:
            print("⚡ [L1-D] Search returned empty result.")

    except Exception as e:
        print(f"⚡ [L1-D] Search error (non-fatal): {e}")
        search_results = "Web search unavailable. Using clinical knowledge only."

    return {"l1_search_results": search_results}


# ─────────────────────────────────────────────────────────────────────────────
# MERGE: Combine all parallel results into rich context
# ─────────────────────────────────────────────────────────────────────────────

def l1_merge_node(state: AgentState) -> dict:
    """
    Merge Node — Combines all L1 parallel branch results.
    Assembles a rich, structured context string for the Smart Persona.
    Called only after all parallel branches complete.
    """
    print("⚡ [L1-MERGE] Assembling Smart L1 context...")

    snapshot = state.get("l1_patient_snapshot") or {}
    memories = state.get("l1_memories") or "No prior memories."
    reminders = state.get("l1_reminders") or []
    search_results = state.get("l1_search_results") or ""
    sub_intent = state.get("triage_sub_intent", "pure_greeting")

    # ── Format patient snapshot ──
    name = snapshot.get("first_name") or "Beta"
    age = snapshot.get("age")
    conditions = snapshot.get("chronic_conditions") or []
    allergies = snapshot.get("allergies") or "None recorded"
    meds = snapshot.get("recent_meds") or []

    snapshot_str = f"""PATIENT PROFILE:
- Name: {name}{f', Age {age}' if age else ''}
- Conditions: {', '.join(conditions) if conditions else 'None recorded'}
- Allergies: {allergies}
- Current Medications: {json.dumps(meds, default=str) if meds else 'None scheduled'}"""

    # ── Format reminders ──
    if reminders:
        reminder_lines = [f"  • {r.get('medicine', 'Unknown')} at {r.get('time', 'scheduled time')} (streak: {r.get('streak', 0)} days)" for r in reminders]
        reminders_str = "TODAY'S MEDICATION REMINDERS:\n" + "\n".join(reminder_lines)
    else:
        reminders_str = "TODAY'S MEDICATION REMINDERS:\n  • No medications scheduled for today."

    # ── Format long-term memories ──
    memories_str = f"LONG-TERM MEMORY FACTS:\n{memories}"

    # ── Assemble full context ──
    context_parts = [snapshot_str, reminders_str, memories_str]

    if search_results and sub_intent == "factual_query":
        context_parts.append(f"REAL-TIME WEB SEARCH RESULTS:\n{search_results}")

    l1_context = "\n\n".join(context_parts)

    print(f"⚡ [L1-MERGE] Context assembled. Branches: snapshot={bool(snapshot)}, memories={bool(memories)}, reminders={len(reminders)}, search={'YES' if search_results and sub_intent == 'factual_query' else 'NO'}")

    return {"l1_context": l1_context}
