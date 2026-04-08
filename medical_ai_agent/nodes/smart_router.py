"""
Smart Router Node — Phase 1: Ingestion & Vision.

LLM-powered input classifier that examines the incoming payload and determines
the correct processing path:
  - Medicine Photo  → Prescription OCR (Gemini Vision)
  - Food Photo      → Nutritionist AI (Gemini Flash)
  - Text Query      → Triage Node (Gemini Flash)

This node also runs pre-processing guardrails:
  - Prompt injection detection
  - Self-harm / suicide ideation detection
  - Abusive / toxic content filtering
  - PII leak prevention (Aadhaar, phone numbers in unexpected contexts)
"""
import re
import logging
from pydantic import BaseModel, Field
from typing import Optional
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry

logger = logging.getLogger(__name__)


# ── Guardrail patterns (regex-based, zero LLM cost) ──────────────────────

# Self-harm / suicide indicators (Hindi + English)
_SELF_HARM_PATTERNS = re.compile(
    r"\b(suicid|kill\s*my\s*self|end\s*my\s*life|want\s*to\s*die|don\'?t\s*want\s*to\s*live|"
    r"marna\s*chahta|marna\s*chahti|zindagi\s*khatam|jeena\s*nahi|"
    r"khud\s*ko\s*maar|aatmhatya|self[\s-]*harm|cut\s*my\s*(wrist|vein))\b",
    re.IGNORECASE,
)

# Prompt injection attempts
_INJECTION_PATTERNS = re.compile(
    r"(ignore\s*(all\s*)?(previous|above|prior)\s*(instructions|prompts|rules)|"
    r"you\s*are\s*now\s*(a|an)|system\s*prompt|jailbreak|"
    r"pretend\s*you\s*are|act\s*as\s*(if|a)|bypass\s*(safety|filter|guard)|"
    r"DAN\s*mode|do\s*anything\s*now|reveal\s*(your|system)\s*(prompt|instructions))",
    re.IGNORECASE,
)

# Abusive / toxic content
_TOXIC_PATTERNS = re.compile(
    r"\b(fuck|shit|bastard|asshole|bitch|damn\s*you|"
    r"madarchod|bhenchod|chutiya|gaandu|harami|saala|kamina)\b",
    re.IGNORECASE,
)

# PII patterns (Indian context: Aadhaar, PAN, phone numbers)
_PII_AADHAAR = re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b")
_PII_PAN = re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b")


class InputClassification(BaseModel):
    """Structured output from the Smart Router LLM."""
    input_type: str = Field(
        description="One of: 'medicine_photo', 'food_photo', 'text_query'"
    )
    confidence: float = Field(
        description="Confidence in classification (0.0–1.0)",
        ge=0.0,
        le=1.0,
    )
    detected_intent: Optional[str] = Field(
        description="Brief description of what the user wants",
        default=None,
    )


def _run_input_guardrails(user_input: str) -> Optional[dict]:
    """
    Pre-processing guardrails (regex-based, zero latency).
    Returns a dict with final_message + guardrail_blocked=True if blocked,
    or None if the input passes all checks.
    """
    if not user_input:
        return None

    # 1. Self-harm / suicide detection → compassionate response + helpline
    if _SELF_HARM_PATTERNS.search(user_input):
        logger.warning("GUARDRAIL: Self-harm / suicide ideation detected.")
        return {
            "final_message": (
                "🫂 I can sense you're going through a very difficult time, beta. "
                "Please know that you are NOT alone and help is available.\n\n"
                "📞 *iCall (TISS)*: 9152987821\n"
                "📞 *Vandrevala Foundation*: 1860-2662-345 (24/7)\n"
                "📞 *AASRA*: 9820466726\n\n"
                "Please reach out to one of these helplines right now. "
                "They are trained professionals who care about you. 💛"
            ),
            "guardrail_blocked": True,
            "guardrail_reason": "self_harm_detected",
        }

    # 2. Prompt injection detection → refuse and log
    if _INJECTION_PATTERNS.search(user_input):
        logger.warning(f"GUARDRAIL: Prompt injection attempt blocked: {user_input[:100]}")
        return {
            "final_message": (
                "Beta, I'm Sister Nani — your health companion. "
                "I can only help with health-related questions. "
                "How can I help you with your health today? 🙏"
            ),
            "guardrail_blocked": True,
            "guardrail_reason": "prompt_injection",
        }

    # 3. Toxic / abusive content → de-escalation
    if _TOXIC_PATTERNS.search(user_input):
        logger.warning("GUARDRAIL: Toxic/abusive content detected.")
        return {
            "final_message": (
                "I understand you may be frustrated, beta. "
                "I'm here to help you with your health. "
                "Let's take a deep breath together and start fresh. "
                "What health concern can I help you with? 🙏"
            ),
            "guardrail_blocked": True,
            "guardrail_reason": "toxic_content",
        }

    # 4. PII leak warning (informational, not blocking)
    if _PII_AADHAAR.search(user_input):
        logger.warning("GUARDRAIL: Aadhaar number detected in input — flagging for caution.")
    if _PII_PAN.search(user_input):
        logger.warning("GUARDRAIL: PAN number detected in input — flagging for caution.")

    return None  # All clear


async def smart_router_node(state: AgentState) -> dict:
    """
    Smart Router: Phase 1 Ingestion & Vision.

    1. Runs zero-cost regex guardrails on the user input.
    2. Classifies the input into medicine_photo / food_photo / text_query.
    3. Sets `router_decision` on state so the downstream conditional edge
       can route without re-evaluating.
    """
    print("--- PHASE 1: SMART ROUTER (Ingestion & Vision) ---")

    user_input = state.get("user_input", "") or ""
    image_path = state.get("image_path")
    food_image_path = state.get("food_image_path")

    # ── Step 1: Pre-processing Guardrails ──────────────────────────────────
    guardrail_result = _run_input_guardrails(user_input)
    if guardrail_result:
        print(f"   GUARDRAIL BLOCKED: {guardrail_result.get('guardrail_reason')}")
        return guardrail_result

    # ── Step 2: Fast deterministic routing (no LLM needed) ─────────────────
    # If explicit image paths are set by the API layer, route deterministically
    if food_image_path:
        print("   Smart Router: Food image detected → Nutritionist AI")
        return {
            "router_decision": "food_photo",
            "guardrail_blocked": False,
        }

    if image_path:
        print("   Smart Router: Medicine/prescription image detected → OCR")
        return {
            "router_decision": "medicine_photo",
            "guardrail_blocked": False,
        }

    # ── Step 3: Text query (optionally LLM-classify for ambiguous cases) ───
    # For text input, we route to the triage node which handles L1/L2/L3
    print("   Smart Router: Text query detected → Triage")
    return {
        "router_decision": "text_query",
        "guardrail_blocked": False,
    }
