"""
Response Quality Monitor — Intelligent Deep Reasoning Activator

This node runs AFTER the synthesizer and BEFORE the memory extractor in the main graph.
It analyzes both the user's question and the synthesizer's response to decide
whether the query needs deeper clinical investigation via the Deep Reasoning sub-graph.

This replaces the fragile `[OFFER_DEEP_RESEARCH]` tag approach with a dedicated
LLM-based quality assessment.
"""

import json
import re
from typing import Dict, Any
from hierarchical_agent.state import AgentState
from hierarchical_agent.llm_client import get_genai_client, get_genai_response

# ── Monitor Prompt ────────────────────────────────────────────────────────────

MONITOR_PROMPT = """You are a Clinical Quality Monitor. Your job is to evaluate whether a medical AI's response was sufficient or if the patient needs a deeper, interactive diagnostic interview.

**Patient Query:**
"{query}"

**AI Response:**
"{response}"

**Patient Profile:**
{profile}

---

**CRITICAL RULES - CHECK THESE FIRST:**

1. **WELLNESS/LIFESTYLE QUERIES** — If the query asks for:
   - Diet tips or nutrition advice
   - Lifestyle recommendations
   - General health tips
   - Home remedies
   - "What should I eat/drink/avoid"
   → DO NOT activate deep reasoning. Set activate_deep=false regardless of score.

2. **CLEAR INFORMATIONAL QUERIES** — If the query is asking for:
   - Facts about a condition
   - General medical information
   - How-to questions
   → DO NOT activate deep reasoning.

---

**Evaluate the response against these criteria (ONLY if above rules don't apply):**

1. **Query Vagueness** (0-3): How vague is the patient's query?
   - 0 = Very clear ("What is the dosage of ibuprofen for adults?")
   - 1 = Somewhat clear ("My knee hurts after running")
   - 2 = Vague ("I have a headache")
   - 3 = Very vague ("I don't feel well" / "something is wrong")

2. **Missing Clinical Info** (0-3): How much critical information is missing?
   - 0 = All key info present (what, where, duration, severity, context)
   - 1 = One minor gap
   - 2 = Two or more gaps (no duration, no severity, etc.)
   - 3 = Almost no clinical context provided

3. **Response Specificity** (0-3): How generic was the AI's response?
   - 0 = Highly specific and actionable
   - 1 = Mostly specific but could be more targeted
   - 2 = Somewhat generic (applies to many conditions)
   - 3 = Very generic (boilerplate advice)

4. **Differential Complexity** (0-3): Could this be multiple conditions?
   - 0 = Clearly one condition
   - 1 = Likely one condition, minor alternatives
   - 2 = Two or three likely possibilities
   - 3 = Multiple serious possibilities requiring investigation

**Scoring:**
- Total score = sum of all four criteria (0-12)
- If total >= 5 AND query is NOT wellness/lifestyle: ACTIVATE deep reasoning
- If total < 5: DO NOT activate (the response was sufficient)

**Return ONLY a raw JSON object:**
{{
  "vagueness": <0-3>,
  "missing_info": <0-3>,
  "response_specificity": <0-3>,
  "differential_complexity": <0-3>,
  "total_score": <0-12>,
  "activate_deep": <true|false>,
  "reason": "<one-sentence explanation>"
}}

Return ONLY the JSON. No markdown, no code fences, no extra text."""


# ── Node Implementation ──────────────────────────────────────────────────────

async def response_quality_monitor_node(state: AgentState) -> Dict[str, Any]:
    """
    Analyzes the synthesizer's output quality and decides whether to
    activate the Deep Reasoning sub-graph for a clinical interview.
    
    IMPORTANT: Wellness/lifestyle queries should NEVER trigger deep reasoning.
    """
    print(">>> NODE: response_quality_monitor")

    query = state.get("query", "")
    response = state.get("final_response", "")
    
    # Extract state flags with explicit variables for debugging
    is_wellness = state.get("is_wellness", False)
    is_greeting = state.get("is_greeting", False)
    is_non_medical = state.get("is_non_medical", False)
    
    print(f"  [Monitor] State check: is_wellness={is_wellness}, is_greeting={is_greeting}, is_non_medical={is_non_medical}")

    # CRITICAL: Wellness/lifestyle queries should NEVER trigger deep reasoning
    # This check must happen BEFORE any LLM call to avoid silent API usage
    if is_wellness:
        print("  [Monitor] Wellness/lifestyle query — explicitly skipping deep reasoning. No LLM call needed.")
        return {"activate_deep_env": False, "quality_monitor_reason": "Wellness/lifestyle query - no diagnostic interview needed"}

    # Skip for non-medical or greeting queries
    if is_non_medical or is_greeting:
        print("  [Monitor] Non-medical/greeting query — skipping quality check.")
        return {}

    # If deep reasoning already completed, don't re-trigger
    if state.get("deep_reasoning_complete"):
        print("  [Monitor] Deep reasoning already completed — skipping.")
        return {}

    # If synthesizer already flagged it, honor that
    if state.get("activate_deep_env"):
        print("  [Monitor] Synthesizer already flagged for deep reasoning.")
        return {}

    # If no response was generated, skip
    if not response or len(response) < 20:
        print("  [Monitor] No meaningful response to evaluate -- skipping.")
        return {}

    # Build patient profile context
    from hierarchical_agent.curemate_memory import memory_bank
    user_id = state.get("user_id", "default_user")
    patient_profile = memory_bank.load_semantic_profile(user_id)

    monitor_payload = MONITOR_PROMPT.format(
        query=query,
        response=response[:1500],  # Cap response length for efficiency
        profile=patient_profile[:500] if patient_profile else "No profile available."
    )

    try:
        response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=monitor_payload,
            system_instruction="You are a JSON-only quality assessment engine. Output only valid JSON.",
            temperature=0
        )
        raw = response.text.replace("```json", "").replace("```", "").strip()
        verdict = json.loads(raw)

        total = verdict.get("total_score", 0)
        activate = verdict.get("activate_deep", False)
        reason = verdict.get("reason", "")

        print(f"  [Monitor] Score: {total}/12 | Activate: {activate} | Reason: {reason}")

        result = {
            "quality_monitor_reason": reason,
        }

        if activate:
            result["activate_deep_env"] = True

        return result

    except Exception as e:
        print(f"  [Monitor ERROR] {e} -- defaulting to no activation.")
        return {}
