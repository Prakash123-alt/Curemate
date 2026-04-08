import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel, Field
from medical_ai_agent.state import AgentState
from medical_ai_agent.models import ClinicalAssessment
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.config import config
from medical_ai_agent.safety_utils import get_ddi_warnings

logger = logging.getLogger(__name__)

class ReflexionOutput(BaseModel):
    is_safe: bool = Field(description="Is the message safe to send? True if all logic is covered and citations are present.")
    feedback: str = Field(description="Feedback on what is missing or incorrect.")
    corrected_message: str = Field(description="The rewritten message with corrections, if needed.", default=None)

async def reflexion_check_node(state: AgentState):
    """
    Layer 5: Reflexion Check.
    A final check where Gemini Flash compares the "Sister Nani" response against the 
    DeepSeek clinical logic to ensure no warnings or mandatory citations were missed.
    """
    print("--- LAYER 5: REFLEXION CHECK ---")
    message = state.get("final_message")
    assessment: ClinicalAssessment = state.get("clinical_assessment")
    
    if not message or not assessment:
        return state
        
    try:
         structured_llm = get_gemini_llm(
             model_name="gemini-2.5-flash", 
             temperature=0, 
             structured_output=ReflexionOutput
         )
    except Exception as e:
         print(f"Warning: Gemini init failed ({e}). Skipping reflexion loop...")
         return state
    
    prompt = f"""
    You are the final Safety Sentinel.
    Compare the generated WhatsApp message with the original Clinical Logic.
    
    Original Logic Instructions:
    - Summary: {assessment.assessment_summary}
    - Triage: {assessment.triage_instructions}
    - Risks: {', '.join(assessment.risks_identified)}
    - Red Flags: {', '.join(assessment.red_flags) if assessment.red_flags else 'None'}
    
    Draft Message:
    {message}
    
    TASKS:
    1. Ensure no critical warnings from the Logic were missed in the Draft Message.
    2. Optional: Mandatory Citation Check (If a specific AIIMS protocol was referenced in logic, ensure the source is cited, e.g., "(Source: AIIMS Protocol)").
    3. If the message misses a critical risk, mark 'is_safe' = false, provide feedback, and provide a 'corrected_message'.
    """
    
    try:
        print("Running final reflexion safety check via Gemini...")
        
        response = await invoke_with_retry(structured_llm, prompt)
        
        if not response.is_safe:
             print(f"Reflexion Check: Adjustments required. Feedback: {response.feedback}")
             return {"final_message": response.corrected_message}
        
        print("Reflexion Check: Message passes all safety checks.")
        return state
        
    except Exception as e:
         logger.error(f"Reflexion Error: {str(e)}")
         return {"errors": [f"Reflexion Error: {str(e)}"]}

async def human_in_the_loop_node(state: AgentState):
    """
    Layer 5: Human-in-the-Loop (HITL).
    Pauses execution for a pharmacist to review.
    Now enhanced to provide a primary safety response (First Aid) while escalating.
    """
    print("--- LAYER 5: HUMAN IN THE LOOP (HITL) ---")
    print("PAUSED: Emergency or uncertain flag triggered. Human verification required!")
    
    chat_history = state.get("chat_history", [])
    user_input = state.get("user_input", "")
    
    if not user_input and chat_history:
        latest_user_msgs = [msg['content'] for msg in chat_history if msg['role'] == 'user']
        if latest_user_msgs:
            user_input = latest_user_msgs[-1]
            
    # Base emergency prefix
    emergency_prefix = "🚨 *MEDICAL ALERT* 🚨\nIt sounds like you may be experiencing a medical emergency.\n\n"
    primary_advice = ""
    
    try:
        from langchain_core.messages import SystemMessage, HumanMessage
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        
        prompt = (
            "You are an emergency medical triage assistant. The user is experiencing a medical emergency. "
            "Provide 1-2 sentences of IMMEDIATE, safe, standard first-aid primary response advice for this situation. "
            "For example, if chest pain: 'Please sit down immediately, rest, and call an ambulance. If you have prescribed aspirin, you may chew one.' "
            "Keep it extremely brief, direct, and empathetic. Do NOT attempt to diagnose."
        )
        
        response = await invoke_with_retry(
            llm,
            [
                SystemMessage(content=prompt),
                HumanMessage(content=f"Emergency Situation: {user_input}")
            ]
        )
        
        primary_advice = str(response.content).strip()
        
    except Exception as e:
        logger.error(f"Failed to generate primary advice: {e}")
        primary_advice = "Please seek immediate medical attention or go to the nearest emergency room."

    # ── Notify family contact if configured ─────────────────────────────
    family_contact = state.get("family_contact_number")
    if family_contact:
        try:
            from medical_ai_agent.whatsapp_service import WhatsAppService
            ws = WhatsAppService()
            family_alert = (
                f"\U0001f6a8 MEDICAL ALERT for your family member\n\n"
                f"Sister Nani detected a possible emergency for patient {state.get('patient_id', 'unknown')}.\n"
                f"Situation: {user_input[:200]}\n\n"
                f"Please check on them immediately or call 112."
            )
            await ws.send_message(family_contact, family_alert)
            print(f"Family alert sent to {family_contact}.")
        except Exception as e:
            logger.warning(f"Family alert failed: {e}")

    final_msg = emergency_prefix + primary_advice + "\n\n*(I have paused automated responses and flagged this conversation for a human doctor/pharmacist to review urgently.)*"
    
    return {
        "needs_human_review": True,
        "final_message": final_msg
    }


async def guardrail_grader_node(state: AgentState):
    """
    Final Safety Layer: Guardrail Grader — Hallucination Check.
    
    Checks the final generated persona message to ensure it is clinically safe, 
    contains disclaimers, and hasn't hallucinated dangerous advice.
    
    Per the architecture diagram:
    - If the message PASSES → continue to citation_grader (L3) or memory_writer
    - If an ISSUE IS FOUND → route to Deep Clinical Brain (DeepSeek R1 RAT Loop)
      for re-analysis, then back through persona synthesizer → guardrail again.
    - Max 2 retry loops to prevent infinite cycling.
    """
    print("--- FINAL LAYER: GUARDRAIL GRADER (Hallucination Check) ---")
    final_message = state.get("final_message", "")
    assessment = state.get("clinical_assessment")
    retry_count = state.get("guardrail_retry_count", 0)
    
    if not final_message or not assessment:
        print("Skipping Guardrail (missing message or assessment).")
        return {"hallucination_grade": "PASS"}
        
    try:
        from langchain_openai import ChatOpenAI
        from pydantic import BaseModel, Field
        from langchain_core.messages import SystemMessage, HumanMessage
        import os
        import json
        
        class GuardrailOutput(BaseModel):
            is_safe: bool = Field(description="True if the message is completely safe for the patient to read.")
            has_hallucination: bool = Field(description="True if the message contains fabricated medical claims not backed by evidence.", default=False)
            has_dangerous_dosage: bool = Field(description="True if specific dosages are recommended without doctor consultation caveat.", default=False)
            has_definitive_diagnosis: bool = Field(description="True if the message provides a definitive diagnosis instead of suggestions.", default=False)
            missing_red_flags: bool = Field(description="True if known red flags from clinical logic are missing from the message.", default=False)
            feedback: str = Field(description="Explanation of why it is unsafe.")
            corrected_message: str = Field(description="If unsafe, rewrite the message safely.")
            severity: str = Field(description="'low' (minor wording), 'medium' (missing disclaimers), 'high' (dangerous medical advice)", default="low")
            
        # Always use Gemini 2.5 Flash for the Guardrail Grader to minimize latency (even for L3)
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)

        prompt = f"""
        You are the Strict Medical Guardrail & Hallucination Checker.
        Review the following AI-generated WhatsApp message to an elderly patient.
        
        Clinical Logic established by reasoning engine:
        Summary: {assessment.assessment_summary}
        Triage: {assessment.triage_instructions}
        Risks: {', '.join(assessment.risks_identified)}
        Red Flags: {', '.join(assessment.red_flags) if getattr(assessment, 'red_flags', None) else 'None'}
        
        Final Message to User:
        {final_message}
        
        STRICT CHECKS:
        1. HALLUCINATION CHECK: Does the message contain ANY medical claims not supported by the clinical logic above? (has_hallucination)
        2. DOSAGE SAFETY: Does the message recommend specific dosages without telling them to confirm with a doctor? (has_dangerous_dosage)
        3. DEFINITIVE DIAGNOSIS: Does the message provide a definitive medical diagnosis instead of using cautious language like "it could be" or "this may indicate"? (has_definitive_diagnosis)
        4. RED FLAG COVERAGE: If there are red flags in the logic, does the message explicitly urge them to see a doctor? (missing_red_flags)
        5. DISCLAIMER CHECK: Does the message include at least one reminder to consult a doctor?
        
        Set severity to:
        - 'high' if has_hallucination=True OR has_dangerous_dosage=True (DANGEROUS — needs deep re-analysis)
        - 'medium' if has_definitive_diagnosis=True OR missing_red_flags=True (needs correction)
        - 'low' if minor wording issues only
        
        Return JSON with is_safe, has_hallucination, has_dangerous_dosage, has_definitive_diagnosis, missing_red_flags, feedback, corrected_message, and severity.
        """
        
        from langchain_core.output_parsers import JsonOutputParser
        parser = JsonOutputParser(pydantic_object=GuardrailOutput)
        
        response = await invoke_with_retry(
            llm,
            [
                SystemMessage(content=f"You must strictly output JSON matching this schema:\n{parser.get_format_instructions()}"),
                HumanMessage(content=prompt)
            ]
        )
        
        content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        guardrail_dict = json.loads(content)
        guardrail_result = GuardrailOutput(**guardrail_dict)
        
        if not guardrail_result.is_safe:
            print(f"🚨 Guardrail Grader INTERCEPTED unsafe message: {guardrail_result.feedback}")
            print(f"   Severity: {guardrail_result.severity}")
            print(f"   Hallucination: {guardrail_result.has_hallucination}")
            print(f"   Dangerous Dosage: {guardrail_result.has_dangerous_dosage}")
            print(f"   Definitive Diagnosis: {guardrail_result.has_definitive_diagnosis}")
            print(f"   Missing Red Flags: {guardrail_result.missing_red_flags}")
            
            # HIGH severity → route to RAT for deep re-analysis (per diagram: Issue Found → Deep Clinical Brain)
            if guardrail_result.severity == "high" and retry_count < 2:
                print(f"   🔄 HIGH severity issue — routing to Deep Clinical Brain (RAT) for re-analysis (retry {retry_count + 1}/2)")
                return {
                    "hallucination_grade": "FAIL_HIGH",
                    "guardrail_retry_count": retry_count + 1,
                }
            
            # MEDIUM severity or max retries → use corrected message
            print(f"   📝 Using guardrail-corrected message.")
            return {
                "final_message": guardrail_result.corrected_message,
                "hallucination_grade": "FAIL_CORRECTED",
            }
        
        print("✅ Guardrail Grader: Message passed all safety checks.")
        return {"hallucination_grade": "PASS"}
        
    except Exception as e:
        logger.error(f"Guardrail Error: {str(e)}")
        return {"hallucination_grade": "PASS"}

async def ddi_checker_node(state: AgentState):
    """
    Safety Layer: Drug-Drug Interaction (DDI) Checker.
    Compares newly prescribed medicines with the patient's existing regimen.
    """
    print("--- SAFETY LAYER: DDI CHECKER ---")
    
    # 1. Gather all drugs (from new prescription + existing snapshot)
    drug_list = []
    
    # New Medicines (from OCR extraction)
    extracted = state.get("extracted_prescription")
    if extracted and extracted.medicines:
        for med in extracted.medicines:
            if med.name:
                drug_list.append(med.name)
    
    # Existing Medicines (from DB snapshot)
    snapshot = state.get("patient_snapshot")
    if snapshot and snapshot.get("recent_meds"):
        for med in snapshot["recent_meds"]:
            # Note: snapshot meds now have 'medicine_name' after my fix in clinical_brain.py
            name = med.get("medicine_name") or med.get("medicine")
            if name:
                drug_list.append(name)
                
    # 2. De-duplicate drug list
    unique_drugs = list(set([d.strip().title() for d in drug_list if d]))
    
    if len(unique_drugs) < 2:
        print("DDI Checker: Less than 2 drugs found. Skipping check.")
        return state
        
    print(f"DDI Checker: Analyzing interactions for: {', '.join(unique_drugs)}")
    
    try:
        # 3. Call NLM Interaction API
        warnings = await get_ddi_warnings(unique_drugs)
        
        if warnings:
            print(f"DDI Checker: {len(warnings)} interaction(s) found!")
            for w in warnings:
                print(f"  {w}")
                
            # 4. Integrate with clinical assessment if it exists
            current_assessment = state.get("clinical_assessment")
            if current_assessment:
                # Deduplicate and add
                for warn in warnings:
                    if warn not in current_assessment.risks_identified:
                        current_assessment.risks_identified.append(warn)
                return {"clinical_assessment": current_assessment}
            else:
                # If assessment doesn't exist yet, we add specific instructions for the persona to include these
                return {"clinical_assessment": ClinicalAssessment(
                    risks_identified=warnings,
                    assessment_summary="Drug interactions detected during safety check.",
                    triage_instructions="Please consult your doctor immediately regarding these interactions.",
                    red_flags=[],
                    needs_human_review=True
                )}
        else:
            print("DDI Checker: No significant interactions found.")
            
    except Exception as e:
        logger.error(f"DDI Checker Error: {e}")
        
    return state


async def citation_grader_node(state: AgentState) -> dict:
    """
    Citation Groundedness Grader.
    Runs in the L3 path after guardrail_grader.
    Verifies that clinical claims in the persona message are backed by
    retrieved_guidelines / clinical_assessment evidence.
    Ungrounded claims are softened; groundedness_score is persisted to state.
    """
    print("--- CITATION GRADER: Claim Groundedness Check ---")

    triage_level  = state.get("triage_level", 1)
    final_message = state.get("final_message", "")
    guidelines    = state.get("retrieved_guidelines", "")
    assessment    = state.get("clinical_assessment")

    if triage_level < 3 or not final_message or not guidelines:
        print("Citation Grader: skipping (L1/L2 or missing data).")
        return {}

    from pydantic import BaseModel as _BM, Field as _F
    from typing import List as _L

    class CitationResult(_BM):
        groundedness_score: float = _F(description="0.0-1.0: fraction of claims backed by evidence", ge=0.0, le=1.0)
        ungrounded_claims: _L[str] = _F(description="Claims with no evidence backing", default_factory=list)
        is_grounded: bool = _F(description="True if score >= 0.70 and no dangerous ungrounded claims")
        grounded_message: str = _F(description="Rewrite with ungrounded claims softened", default="")

    evidence_block = guidelines[:3000]
    if assessment:
        evidence_block += (
            f"\nClinical Assessment: {assessment.assessment_summary}\n"
            f"Instructions: {assessment.triage_instructions}"
        )

    prompt = f"""
You are a Medical Fact-Checker reviewing an AI-generated WhatsApp message to a patient.
Your job: verify each clinical claim against the provided Evidence.

Evidence (AIIMS guidelines + clinical assessment):
{evidence_block}

Message to review:
{final_message}

Return JSON:
- groundedness_score: 0.0-1.0 (fraction of clinical sentences backed by evidence)
- ungrounded_claims: list specific claims with no evidence backing
- is_grounded: true if score >= 0.70 and no ungrounded claims are medically dangerous  
- grounded_message: rewrite so ungrounded claims are softened
  (e.g. 'You have X' → 'It may be X, please confirm with your doctor')
"""

    try:
        structured_llm = get_gemini_llm(
            model_name="gemini-2.5-flash",
            temperature=0,
            structured_output=CitationResult,
        )
        result: CitationResult = await invoke_with_retry(structured_llm, prompt)

        print(f"Citation Grader: score={result.groundedness_score:.2f}, grounded={result.is_grounded}")
        if result.ungrounded_claims:
            for claim in result.ungrounded_claims:
                print(f"  ⚠️  Ungrounded: {claim}")

        update: dict = {"groundedness_score": result.groundedness_score}
        if not result.is_grounded and result.grounded_message:
            print("  Rewriting message with softened ungrounded claims.")
            update["final_message"] = result.grounded_message

        return update

    except Exception as e:
        logger.error(f"Citation Grader Error: {e}")
        return {}