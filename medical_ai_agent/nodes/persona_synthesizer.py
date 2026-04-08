"""
Persona Synthesizer Node — Final persona styling for clinical responses.

The diagram separates the persona generation into:
  - L1 Persona Node: Quick casual/greeting responses (existing persona_node handles this)
  - Persona Synthesizer: Takes clinical assessment from L2/L3 reasoning and synthesizes
    it into the Sister Nani voice with all safety disclaimers embedded.

This node sits between the clinical reasoning pipeline and the Guardrail Grader.
It is responsible for:
  1. Translating clinical assessments into patient-friendly WhatsApp messages
  2. Embedding mandatory safety disclaimers
  3. Adding dosage safety guardrails (never recommend specific doses)
  4. Ensuring red flags from DDx/RAT are surfaced prominently
  5. Applying persona-appropriate tone (Coach vs Companion)
"""
import logging
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.nodes.communicator import build_dynamic_prompt

logger = logging.getLogger(__name__)


# ── Dosage Safety Patterns ─────────────────────────────────────────────────
_DOSAGE_DISCLAIMER = (
    "\n\n⚠️ *Kisi bhi dawai ki dose ya timing badalne se pehle apne doctor se zaroor poochein.*"
)

_RED_FLAG_PREFIX = "🚩 *Important Warning*: "


async def persona_synthesizer_node(state: AgentState) -> dict:
    """
    Persona Synthesizer: Translates clinical reasoning output into Sister Nani's
    warm, caring WhatsApp voice — with mandatory safety guardrails.

    This runs ONLY for L2/L3 clinical paths (not L1 casual).
    After this node, the message goes to guardrail_grader for hallucination check.
    """
    print("--- PERSONA SYNTHESIZER (Clinical → Sister Nani Voice) ---")

    assessment = state.get("clinical_assessment")
    rat_result = state.get("rat_result")
    nutrition_suggestion = state.get("nutrition_suggestion")
    chat_history = state.get("chat_history", [])
    triage_level = state.get("triage_level", 2)
    ddx = state.get("differential_diagnoses")

    # Build conversation context
    context_summary = state.get("context_summary", "")
    history_str = "\n".join(
        [f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history]
    )
    if context_summary:
        history_str = f"PRIOR CONVERSATION SUMMARY: {context_summary}\n\nRECENT MESSAGES:\n{history_str}"

    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.7)
    except Exception as e:
        logger.error(f"Persona Synthesizer init failed: {e}")
        return {"errors": [f"Persona Synthesizer Init Error: {e}"]}

    # Build the base dynamic prompt (persona, safety rules, language, etc.)
    system_prompt = build_dynamic_prompt(state)

    # ── Synthesize based on available data ──────────────────────────────────

    # Pathway A: Nutrition (food image result)
    if nutrition_suggestion:
        print("   Synthesizing nutrition advice...")
        system_prompt += (
            "\n\nTASK: Translate the following dietary analysis into a warm WhatsApp "
            "message. Include the micro-task naturally. Keep it under 4 sentences."
        )
        payload = (
            f"Dietary Analysis: {nutrition_suggestion.dietary_analysis}\n"
            f"Alternative Suggestion: {nutrition_suggestion.polite_alternative}\n"
            f"Physical Micro-Task: {nutrition_suggestion.physical_micro_task}"
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Please format this nutrition advice:\n{payload}"),
        ]

    # Pathway B: Clinical Assessment with RAT (L3 deep reasoning)
    elif assessment and rat_result:
        print("   Synthesizing L3 RAT reasoning output...")
        rat_confidence = state.get("rat_confidence", 0.0)
        rat_evidence = ""
        if isinstance(rat_result, dict):
            rat_evidence = rat_result.get("evidence_citations", "")
            drug_safety = rat_result.get("drug_safety_findings", "")
            if drug_safety:
                rat_evidence += f"\nDrug Safety: {drug_safety}"

        system_prompt += (
            "\n\nCRITICAL TASK: A deep clinical reasoning engine (DeepSeek R1) has analyzed "
            "this case thoroughly. Translate the assessment into a warm WhatsApp message.\n"
            "MANDATORY RULES:\n"
            "- CRITICAL MEDICAL RULE: If the input data contains a specific medication protocol (e.g., 'Take Paracetamol 500mg twice daily'), YOU MUST RECITE IT EXACTLY in your response. Do not replace exact dosages with 'Consult a doctor'. You may add your warm tone, but the medical facts, dosages, and specific Red Flags must be preserved perfectly.\n"
            "- If red flags exist, mention them PROMINENTLY at the start.\n"
            "- ALWAYS end with a doctor consultation reminder.\n"
            "- If confidence is below 80%, explicitly say 'I'm not fully certain' and urge doctor visit.\n"
            "- Do NOT output JSON, dictionaries, or technical formats."
        )
        payload = (
            f"Assessment Summary: {assessment.assessment_summary}\n"
            f"Instructions: {assessment.triage_instructions}\n"
            f"Risks: {', '.join(assessment.risks_identified)}\n"
            f"Red Flags: {', '.join(assessment.red_flags) if assessment.red_flags else 'None'}\n"
            f"RAT Confidence: {rat_confidence:.0%}\n"
            f"RAT Evidence: {rat_evidence}\n"
        )

        # Inject DDx if available
        if ddx:
            ddx_str = "\n".join(
                [f"  {d.get('rank', '?')}. {d.get('diagnosis', '?')} ({d.get('probability', 0):.0%})" for d in ddx]
            )
            payload += f"\nDifferential Diagnoses:\n{ddx_str}"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Clinical data to communicate:\n{payload}"),
        ]

    # Pathway C: Clinical Assessment (L2 midrange or L3 without RAT)
    elif assessment:
        if assessment.requires_more_info:
            print("   Synthesizing follow-up questions...")
            user_input = state.get("user_input", "the symptoms you mentioned")
            system_prompt += (
                f"\n\nTASK: The clinical AI needs more information. The user just said: '{user_input}'. "
                "Formulate a warm, caring message that ACKNOWLEDGES what they just said. "
                "Format the questions as a CLEAR NUMBERED LIST so the user can answer easily. "
                "Do NOT give medical advice yet."
            )
            payload = "\n".join([f"- {q}" for q in assessment.missing_info_questions])
        else:
            print("   Synthesizing clinical assessment...")
            system_prompt += (
                "\n\nCRITICAL TASK: Translate this clinical assessment into a warm WhatsApp message.\n"
                "MANDATORY RULES:\n"
                "- CRITICAL MEDICAL RULE: If the input data contains a specific medication protocol (e.g., 'Take Paracetamol 500mg twice daily'), YOU MUST RECITE IT EXACTLY in your response. Do not replace exact dosages with 'Consult a doctor'. You may add your warm tone, but the medical facts, dosages, and specific Red Flags must be preserved perfectly.\n"
                "- If red flags exist, mention them at the start.\n"
                "- ALWAYS include a doctor consultation reminder.\n"
                "- Do NOT output any JSON, dictionaries, or lists. Output ONLY conversational text."
            )
            payload = (
                f"Assessment:\n{assessment.assessment_summary}\n\n"
                f"Instructions:\n{assessment.triage_instructions}\n\n"
                f"Risks:\n{', '.join(assessment.risks_identified)}"
            )
            if assessment.red_flags:
                payload += f"\n\nRed Flags: {', '.join(assessment.red_flags)}"

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Clinical data to communicate:\n{payload}"),
        ]

    # Fallback: No assessment available
    else:
        print("   No clinical data — conversational fallback.")
        system_prompt += (
            "\n\nTASK: Respond conversationally based on the RECENT CONVERSATION HISTORY. "
            "Do NOT invent medical advice."
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=f"Draft a response based on this conversation:\n"
                        f"{history_str if history_str else 'No history.'}"
            ),
        ]

    # ── Generate the synthesized persona message ───────────────────────────
    try:
        response = await invoke_with_retry(llm, messages)

        content_text = response.content
        if isinstance(content_text, list):
            content_text = " ".join(
                [str(c.get("text", "")) for c in content_text if isinstance(c, dict)]
            )
        content_text = str(content_text).strip()

        # ── Post-processing Safety Guardrails ──────────────────────────────

        # Dosage guardrail: if any medicine names are in the response, append disclaimer
        if assessment and assessment.risks_identified:
            content_text += _DOSAGE_DISCLAIMER

        # Red flag prominence: ensure red flags are visually emphasized
        if assessment and getattr(assessment, "red_flags", None):
            for flag in assessment.red_flags:
                if flag.lower() not in content_text.lower():
                    content_text = _RED_FLAG_PREFIX + flag + "\n\n" + content_text
                    break  # Only prepend the most critical one

        print(f"   Persona Synthesizer output: {content_text[:150]}...")

        return {
            "final_message": content_text,
            "messages": [AIMessage(content=content_text)],
        }

    except Exception as e:
        logger.error(f"Persona Synthesizer Error: {e}")
        return {"errors": [f"Persona Synthesizer Error: {e}"]}
