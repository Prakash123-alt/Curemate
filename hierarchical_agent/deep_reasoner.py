"""
Deep Reasoner — Interview & Chain-of-Thought Diagnosis Nodes.

These nodes are embedded directly in the unified main graph (graph.py).
They run AFTER the quality_monitor flags activate_deep_env=True.

Flow: quality_monitor → triage → interview (interrupt loop) → diagnosis → memory

Enhanced with:
- Confidence scoring for diagnoses
- Retry logic for LLM failures
- Structured logging
- Performance metrics tracking
"""

import os
import re
import logging
import time
import asyncio
from typing import Dict, Any, List, Tuple, Optional
from dataclasses import dataclass
from dotenv import load_dotenv

# Configure logging
logger = logging.getLogger(__name__)

load_dotenv()
os.environ.setdefault("GOOGLE_CLOUD_QUOTA_PROJECT", "curemate-490816")

from google import genai
from google.genai import types
from langgraph.types import interrupt

from hierarchical_agent.curemate_memory import memory_bank, get_relevant_episodes_for_query
from hierarchical_agent.llm_client import get_genai_client, get_genai_response

# ── Client & Model ────────────────────────────────────────────────────────────
_client = get_genai_client()

# High-reasoning model for CoT diagnosis
MODEL_ID = "gemini-3.1-pro-preview"

MAX_INTERVIEW_TURNS = 3  # Maximum number of follow-up questions before forcing diagnosis
MAX_RETRY_ATTEMPTS = 3   # Maximum retries for LLM calls
RETRY_DELAY_SECONDS = 1  # Delay between retries

@dataclass
class DiagnosisConfidence:
    """Structured confidence scoring for diagnoses."""
    overall_score: float  # 0.0 to 1.0
    data_completeness: float  # How complete was the patient data
    clinical_certainty: float  # How certain is the diagnosis
    risk_level: str  # GREEN, AMBER, RED
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "overall_score": self.overall_score,
            "data_completeness": self.data_completeness,
            "clinical_certainty": self.clinical_certainty,
            "risk_level": self.risk_level
        }

# Safety settings — relaxed for medical content
SAFETY_SETTINGS = [
    types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH",        threshold="OFF"),
    types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT",  threshold="OFF"),
    types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT",  threshold="OFF"),
    types.SafetySetting(category="HARM_CATEGORY_HARASSMENT",         threshold="OFF"),
]

GENERATE_CONFIG = types.GenerateContentConfig(
    temperature=0.3,
    max_output_tokens=4096,
    safety_settings=SAFETY_SETTINGS,
)


# ── Prompt Builders ───────────────────────────────────────────────────────────

def _build_triage_prompt(query: str, patient_profile: str) -> str:
    """Phase 1: Structured Clinical Completeness Scoring."""
    return f"""You are Sister Nani, a senior clinical AI triage specialist.

**Patient Medical Records (Long-Term Memory):**
{patient_profile}

**Patient's current query:**
"{query}"

**Your task -- STRUCTURED TRIAGE SCORING:**
Rate the clinical information completeness on each dimension (0-2 each):

| Dimension        | 0 = Missing              | 1 = Partial             | 2 = Clear                 |
|------------------|--------------------------|-------------------------|---------------------------|
| WHAT             | No symptom identified    | Vague symptom           | Specific symptom/concern  |
| WHERE            | No location mentioned    | General area            | Precise location          |
| DURATION         | No timeline given        | Approximate timeline    | Exact timeline            |
| SEVERITY         | No severity indicated    | Some indication         | Quantified severity       |
| CONTEXT          | No history/meds/triggers | Partial context         | Full relevant context     |

**Scoring Rules:**
- Check the Patient Medical Records above. If the profile already contains relevant info (e.g., medications, chronic conditions), count those dimensions as partially or fully satisfied.
- Total score range: 0-10
- If total score >= 6: respond with READY_TO_DIAGNOSE
- If total score < 6: respond with NEEDS_INTERVIEW

**Output format (EXACTLY this, nothing else):**
WHAT:<0-2> WHERE:<0-2> DURATION:<0-2> SEVERITY:<0-2> CONTEXT:<0-2> TOTAL:<0-10>
<READY_TO_DIAGNOSE or NEEDS_INTERVIEW>"""


def _build_interview_prompt(query: str, patient_profile: str, history: List[str], turn: int) -> str:
    """Phase 2: SOCRATES & OPQRST-based adaptive clinical questioning."""
    history_text = ""
    if history:
        pairs = []
        for i in range(0, len(history), 2):
            q = history[i]
            a = history[i + 1] if i + 1 < len(history) else "[waiting for answer]"
            pairs.append(f"  Q{i//2 + 1}: {q}\n  A{i//2 + 1}: {a}")
        history_text = "\n**Interview so far:**\n" + "\n".join(pairs)

    return f"""You are Sister Nani, a caring senior clinical AI interviewer.
This is question {turn} of maximum {MAX_INTERVIEW_TURNS}.

**Patient Medical Records:**
{patient_profile}

**Patient's original query:** "{query}"
{history_text}

**Your task -- ASK ONE STRATEGIC FOLLOW-UP QUESTION**

Use the **SOCRATES** and **OPQRST** clinical frameworks to identify the most critical missing information:
  - **S**ite / **O**nset (OPQRST): Where is it and when did it start?
  - **C**haracter / **Q**uality (OPQRST): What does it feel like exactly?
  - **R**adiation / **R**egion (OPQRST): Does it move?
  - **A**ssociated symptoms: Anything else happening?
  - **T**iming: Is it constant or coming and going?
  - **E**xacerbating/Relieving / **P**rovocation (OPQRST): What makes it better or worse?
  - **S**everity (1-10 scale).

**Clinical Priority:**
1. **Red Flags first**: If the patient's query suggests an emergency (chest pain, stroke signs, severe bleeding), your question MUST screen for immediate life-threats.
2. **Clarification**: If the query is vague, get specific (e.g., "Where exactly on your abdomen?").
3. **Context**: If the "What" and "Where" are clear, ask about "When" and "Triggers".

**Rules:**
- Ask ONLY ONE question (can have 2 related parts).
- Be empathetic. Acknowledge their pain/concern briefly.
- Output ONLY the question itself, nothing else."""


def _build_cot_diagnosis_prompt(query: str, patient_profile: str, history: List[str]) -> str:
    """Phase 3: Multi-differential CoT diagnosis with SBAR Physician Summary."""
    history_text = ""
    if history:
        pairs = []
        for i in range(0, len(history), 2):
            q = history[i]
            a = history[i + 1] if i + 1 < len(history) else "[no answer provided]"
            pairs.append(f"  Q: {q}\n  A: {a}")
        history_text = "\n**Patient Interview Transcript:**\n" + "\n".join(pairs)

    return f"""You are Sister Nani, a senior clinical AI diagnostician. You have finished interviewing the patient.
Now perform a rigorous Chain-of-Thought (CoT) clinical analysis.

**Patient Medical Records (Long-Term Memory):**
{patient_profile}

**Patient's Original Concern:**
"{query}"
{history_text}

---

**STEP 1 -- INTERNAL CHAIN-OF-THOUGHT REASONING (wrap in <think> tags):**

<think>
1. **Chief Complaint Summary:** [One sentence: what is the patient describing?]

2. **Clinical Data Collected (SOCRATES/OPQRST):**
   - Site/Onset/Character/Radiation/Associations/Timing/Exacerbating/Severity

3. **Differential Diagnoses (ranked by probability):**
   - [MOST LIKELY] -- Confidence: [%] -- Evidence: [why]
   - [ALTERNATIVES]

4. **Risk Stratification:** [GREEN/AMBER/RED]

5. **Physician SBAR Formulation:**
   - S (Situation): Current status
   - B (Background): History/Meds
   - A (Assessment): Findings/Probability
   - R (Recommendation): Clinical next steps
</think>

**STEP 2 -- PATIENT-FACING DIAGNOSTIC RESPONSE:**
Write a clear, warm, structured response for the patient.

**Assessment**
- Simple explanation of the most likely condition.
- Confidence level.

**What You Can Do**
- Actionable home care/OTC steps.

**Risk Level: [GREEN/AMBER/RED]**
- Clear explanation of why they are in this category.

**Warning Signs -- Seek Help Immediately If:**
- 3-5 red-flag symptoms.

---

**STEP 3 -- PHYSICIAN-READY SBAR SUMMARY (wrap in <physician_summary> tags):**
Provide a professional, clinical summary that the patient can show to their doctor.

**S (Situation):** Concise summary of chief complaint and current symptoms.
**B (Background):** Relevant medical history, current medications, and allergies.
**A (Assessment):** Clinical findings from the interview and suspected differential diagnoses.
**R (Recommendation):** Suggested clinical tests, specialists to visit, or specific questions for the doctor.

**Tone:** Warm and caring for the patient section; Professional and clinical for the SBAR section.

End with: "This is general guidance based on what you have shared. For a proper diagnosis, please consult your doctor." """


async def _generate(prompt: str, use_grounding: bool = False, include_thoughts: bool = False) -> str:
    """
    Call the LLM and return the text with retry logic.
    
    Features:
    - Automatic retry on transient failures
    - Exponential backoff
    - Performance timing
    """
    start_time = time.time()
    last_error = None
    
    for attempt in range(1, MAX_RETRY_ATTEMPTS + 1):
        try:
            response = await get_genai_response(
                model_name=MODEL_ID,
                prompt=prompt,
                use_grounding=use_grounding,
                include_thoughts=include_thoughts
            )
            elapsed = time.time() - start_time
            logger.info(f"  [Deep Reasoner] LLM response in {elapsed:.2f}s (attempt {attempt})")
            return response.text.strip()
        except Exception as e:
            last_error = e
            logger.warning(f"  [Deep Reasoner] Attempt {attempt}/{MAX_RETRY_ATTEMPTS} failed: {e}")
            if attempt < MAX_RETRY_ATTEMPTS:
                await asyncio.sleep(RETRY_DELAY_SECONDS * attempt)  # Exponential backoff
    
    logger.error(f"  [Deep Reasoner LLM ERROR] All {MAX_RETRY_ATTEMPTS} attempts failed: {last_error}")
    return ""


def _extract_confidence_from_triage(triage_output: str) -> DiagnosisConfidence:
    """Extract confidence scoring from triage output."""
    try:
        # Parse WHAT:X WHERE:X DURATION:X SEVERITY:X CONTEXT:X TOTAL:X format
        scores = {}
        for dimension in ["WHAT", "WHERE", "DURATION", "SEVERITY", "CONTEXT", "TOTAL"]:
            match = re.search(rf"{dimension}:(\d+)", triage_output)
            if match:
                scores[dimension] = int(match.group(1))
        
        total = scores.get("TOTAL", 0)
        data_completeness = total / 10.0  # Normalize to 0-1
        
        # Determine risk level
        if "RED" in triage_output.upper() or "EMERGENCY" in triage_output.upper():
            risk_level = "RED"
            clinical_certainty = 0.9  # High certainty for emergencies
        elif total >= 6:
            risk_level = "GREEN"
            clinical_certainty = 0.7 + (total - 6) * 0.05
        else:
            risk_level = "AMBER"
            clinical_certainty = 0.4 + total * 0.05
        
        overall_score = (data_completeness * 0.6) + (clinical_certainty * 0.4)
        
        return DiagnosisConfidence(
            overall_score=round(overall_score, 2),
            data_completeness=round(data_completeness, 2),
            clinical_certainty=round(clinical_certainty, 2),
            risk_level=risk_level
        )
    except Exception as e:
        logger.warning(f"  [Confidence] Failed to extract scores: {e}")
        return DiagnosisConfidence(
            overall_score=0.5,
            data_completeness=0.5,
            clinical_certainty=0.5,
            risk_level="AMBER"
        )


def _extract_cot_response_and_sbar(full_text: str):
    """Split output into cot_reasoning (<think>…</think>), physician_summary, and patient_response."""
    think_match = re.search(r"<think>(.*?)</think>", full_text, re.DOTALL | re.IGNORECASE)
    sbar_match = re.search(r"<physician_summary>(.*?)</physician_summary>", full_text, re.DOTALL | re.IGNORECASE)
    
    cot = think_match.group(1).strip() if think_match else ""
    sbar = sbar_match.group(1).strip() if sbar_match else ""
    
    # Clean patient response by removing the tags
    patient_response = full_text
    if think_match:
        patient_response = patient_response.replace(think_match.group(0), "")
    if sbar_match:
        patient_response = patient_response.replace(sbar_match.group(0), "")
    
    return cot, patient_response.strip(), sbar


async def _build_patient_profile(state: dict) -> str:
    """
    Build a comprehensive patient profile from state + memory bank.

    UPGRADE: Uses semantic episode retrieval instead of blind [-5:] slice.
    Passes the current query to get_relevant_episodes_for_query() which picks
    the top-5 most clinically relevant episodes (not just most recent), using
    a lightweight Gemini Flash Lite call.

    This replaces the need for the expensive trigger_semantic_consolidation()
    LLM call — saving ~25% LLM cost per deep-reasoning query.
    """
    user_id  = state.get("user_id", "default_user")
    query    = state.get("query", "")

    # Semantic profile (consolidated EHR from Firestore)
    patient_profile = memory_bank.load_semantic_profile(user_id)

    # ── Semantic episode retrieval (replaces blind [-5:] slice) ────────────
    relevant_episodes = await get_relevant_episodes_for_query(
        user_id=user_id,
        query=query,
        top_k=5,
    )
    if relevant_episodes:
        episodes_text = "\n".join(relevant_episodes)
        patient_profile += f"\n\n**Most Relevant Past Episodes (Semantically Selected):**\n{episodes_text}"

    # Inherit research context from the fast pipeline (prevents amnesia)
    search_results = state.get("search_results", [])
    if search_results:
        search_context = "\n".join(search_results)[:2000]
        patient_profile += f"\n\n**Research Already Gathered by Fast Pipeline:**\n{search_context}"

    return patient_profile


# ── Graph Nodes (work with AgentState) ────────────────────────────────────────

async def triage_node(state: dict) -> Dict[str, Any]:
    """Phase 1: Triage Check — evaluating if query has enough clinical context."""
    logger.info("--- [DEEP REASONER] triage_node ---")
    query = state.get("query", "")
    patient_profile = await _build_patient_profile(state)  # async: semantic retrieval

    triage_answer = await _generate(_build_triage_prompt(query, patient_profile))
    
    # Extract confidence scores from triage
    confidence = _extract_confidence_from_triage(triage_answer)
    logger.info(f"  [Triage] Confidence: {confidence.overall_score}, Risk: {confidence.risk_level}")

    if "READY_TO_DIAGNOSE" in triage_answer:
        logger.info("  [Triage] READY_TO_DIAGNOSE detected.")
        return {
            "interview_complete": True,
            "diagnosis_confidence": confidence.to_dict()
        }
    else:
        logger.info("  [Triage] NEEDS_INTERVIEW detected.")
        return {
            "interview_complete": False,
            "diagnosis_confidence": confidence.to_dict()
        }


async def interview_node(state: dict) -> Dict[str, Any]:
    """Phase 2: Interview Loop — Ask up to MAX_INTERVIEW_TURNS targeted questions."""
    logger.info("--- [DEEP REASONER] interview_node ---")
    query = state.get("query", "")
    user_id = state.get("user_id", "default_user")
    history = state.get("deep_reasoning_history", [])
    turn = state.get("interview_turn", 0) + 1

    patient_profile = await _build_patient_profile(state)  # async: semantic retrieval

    question = await _generate(_build_interview_prompt(query, patient_profile, history, turn), use_grounding=True)

    if not question:
        logger.warning("  [Interview] LLM failed to generate question - ending interview.")
        return {"interview_complete": True}

    logger.info(f"  [Interview] Turn {turn}/{MAX_INTERVIEW_TURNS}: {question[:100]}...")

    # Store in memory bank
    try:
        memory_bank.add_episode(user_id, f"Agent asked follow-up: {question}")
    except Exception as e:
        logger.warning(f"  [Interview] Failed to store episode: {e}")

    # Native LangGraph interrupt: pause the graph and return the question to user
    answer = interrupt(question)
    logger.info(f"  [Interview] Received Answer: {str(answer)[:100]}...")

    return {
        "deep_reasoning_history": [question, str(answer)],
        "interview_turn": turn,
        "clarification_questions": [question],
        "interview_complete": False
    }


async def diagnosis_node(state: dict) -> Dict[str, Any]:
    """Phase 3: Chain-of-Thought Diagnosis with Grounding and Thinking."""
    logger.info("--- [DEEP REASONER] diagnosis_node ---")
    start_time = time.time()
    
    query = state.get("query", "")
    user_id = state.get("user_id", "default_user")
    history = state.get("deep_reasoning_history", [])
    patient_profile = await _build_patient_profile(state)  # async: semantic retrieval
    
    # Get existing confidence from triage, or create default
    existing_confidence = state.get("diagnosis_confidence", {})

    # Use Google Search grounding and Thinking mode for the final diagnosis
    full_output = await _generate(
        _build_cot_diagnosis_prompt(query, patient_profile, history),
        use_grounding=True,
        include_thoughts=True
    )
    cot_reasoning, patient_response, sbar = _extract_cot_response_and_sbar(full_output)
    
    # Update confidence based on interview completeness
    interview_turns = len(history) // 2
    data_boost = min(0.2, interview_turns * 0.07)  # Up to 0.2 boost for 3 turns
    
    final_confidence = {
        **existing_confidence,
        "data_completeness": min(1.0, existing_confidence.get("data_completeness", 0.5) + data_boost),
        "interview_turns": interview_turns
    }

    # Save interaction to memory bank (consolidation removed: semantic retrieval is now used instead)
    try:
        fact = f"Deep Reasoning session (interview: {interview_turns} turns): {query[:150]}"
        memory_bank.add_episode(user_id, fact)
        # trigger_semantic_consolidation() no longer needed — get_relevant_episodes_for_query()
        # selects relevant episodes at query time, eliminating the LLM consolidation cost.
    except Exception as e:
        logger.warning(f"  [Diagnosis] Failed to save to memory bank: {e}")
    
    elapsed = time.time() - start_time
    logger.info(f"  [Diagnosis] Completed in {elapsed:.2f}s with {interview_turns} interview turns")

    return {
        "final_response": patient_response,
        "final_message": patient_response,
        "cot_reasoning": cot_reasoning,
        "physician_sbar": sbar,
        "diagnosis_confidence": final_confidence,
        "interview_complete": True,
        "deep_reasoning_complete": True,
        "offer_deep_env": True,  # Offer the standalone REPL after diagnosis
    }


# ── Routing Logic (used by graph.py conditional edges) ────────────────────────

def route_after_triage(state: dict) -> str:
    """After triage: go to interview or skip to diagnosis."""
    if state.get("interview_complete"):
        return "diagnosis"
    return "interview"


def route_after_interview(state: dict) -> str:
    """After interview: loop back or proceed to diagnosis."""
    if state.get("interview_complete") or state.get("interview_turn", 0) >= MAX_INTERVIEW_TURNS:
        return "diagnosis"
    return "interview"
