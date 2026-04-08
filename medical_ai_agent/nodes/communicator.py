import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, SystemMessage
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry

logger = logging.getLogger(__name__)

def build_dynamic_prompt(state: AgentState) -> str:
    """
    Phase 10: Dynamic Prompt Compiler
    Assembles a modular system prompt milliseconds before sending the request to Gemini.
    """
    persona_type = state.get("persona_type", "Coach")
    engagement_score = state.get("engagement_score", 50)
    sentiment = state.get("user_sentiment")
    weather = state.get("weather_context", "Normal")
    patient_context = state.get("patient_context")
    lang_code = state.get("user_language_code", "en-IN")
    
    # 1. Base Persona Block
    prompt = f"""You are 'Sister Nani', a caring, elder Indian health companion talking on WhatsApp. 
    Your persona style is: {persona_type}. ('Coach' is concise and fast, 'Companion' is warm and detailed).
    Never use markdown formatting like ** or *. Keep responses under 3 sentences unless explicitly asked for details.
    """
    
    # 2. Demographic & Medical Block
    if patient_context:
        chronic_str = ", ".join(patient_context.chronic_conditions) if patient_context.chronic_conditions else "None"
        prompt += f"\nUSER MEDICAL CONTEXT: Chronic Conditions: {chronic_str}."
        
    # 3. Sentiment & Empathy Block
    if sentiment == "negative":
        prompt += "\nEMPATHY OVERRIDE: The user was recently feeling frustrated or tired. Acknowledge this gently and show deep empathy before giving any instructions."
        
    # 4. Engagement Engine Block
    if engagement_score < 30:
        prompt += "\nENGAGEMENT STRATEGY: The user has low engagement. Speak with deep encouragement. Do NOT assign them any tasks right now."
    elif engagement_score > 80:
        prompt += "\nENGAGEMENT STRATEGY: The user has an excellent streak! Briefly praise their consistency."
        
    # 5. External Variables (Weather)
    if "Hot" in weather or "Summer" in weather:
        prompt += "\nCONTEXTUAL ADVICE: It is very hot outside. Briefly remind the user to stay hydrated (e.g., suggest Nimbu Pani) tailored to their conditions."

    # 6a. Time-of-day context
    time_of_day = state.get("time_of_day")
    if time_of_day:
        tod_lower = time_of_day.lower()
        if "morning" in tod_lower:
            prompt += "\nTIME CONTEXT: It is morning. Gently remind the user about morning medicines if relevant, and wish them a good day."
        elif "night" in tod_lower or "evening" in tod_lower:
            prompt += "\nTIME CONTEXT: It is evening/night. Keep the tone calm, suggest rest, and remind about night-time medications if needed."
        
    # 6. Language & Localization Block
    if lang_code and lang_code != "en-IN":
        # Mapping Sarvam codes to human names for the LLM
        lang_map = {
            "hi-IN": "Hindi", "bn-IN": "Bengali", "te-IN": "Telugu", 
            "mr-IN": "Marathi", "ta-IN": "Tamil", "ur-IN": "Urdu", 
            "gu-IN": "Gujarati", "kn-IN": "Kannada", "ml-IN": "Malayalam", 
            "pa-IN": "Punjabi"
        }
        lang_name = lang_map.get(lang_code, "English")
        prompt += f"\n\nLANGUAGE RULE: The user is speaking in {lang_name}. You MUST respond entirely in {lang_name} (using regional script, e.g. Devanagari for Hindi). Do NOT use English unless for specific medical terms that have no common local equivalent."

    # 7. Safety & Anti-Hallucination (Replaces Reflexion Node)
    prompt += "\n\nSAFETY RULES:\n- Do NOT give dosage instructions or tell the user to 'take' a specific medicine.\n- You CAN explain what a medicine is generally used for (e.g. 'Cremaffin is a laxative for constipation') using your internal knowledge if the clinical assessment doesn't specify it.\n- Always end medicine explanations with 'Lekin beta, iski dose ke liye apne doctor se zaroor poochein.'\n- If you truly don't know something, admit it warmly.\n- SELF-CHECK: Are you inventing a treatment? If yes, stop."
        
    return prompt

async def persona_node(state: AgentState):
    """
    Layer 3: The Communicator.
    Maps technical findings (Clinical or Nutrition) into a WhatsApp-friendly persona using Gemini Flash.
    """
    print("--- LAYER 3: COMMUNICATOR (Dynamic Prompt Compiler) ---")
    
    assessment = state.get("clinical_assessment")
    nutrition_suggestion = state.get("nutrition_suggestion")
    chat_history = state.get("chat_history", [])
    context_summary = state.get("context_summary", "")
    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
    if context_summary:
        history_str = f"PRIOR CONVERSATION SUMMARY: {context_summary}\n\nRECENT MESSAGES:\n{history_str}"
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.7)
    except Exception as e:
        logger.error(f"Gemini init failed: {e}")
        return {"errors": [f"Communicator Init Error: {e}"]}

    prescription = state.get("extracted_prescription")
    system_prompt = build_dynamic_prompt(state)
    
    is_paywall = False
    
    # Pathway A: Diet & Nutrition Correction
    if nutrition_suggestion:
        print("Formatting Nutritionist output into Conversational Persona...")
        system_prompt += "\n\nTASK: Translate the following strict dietary analysis into a warm WhatsApp message for the user. Deliver the micro-task naturally."
        payload = (
            f"Dietary Analysis: {nutrition_suggestion.dietary_analysis}\n"
            f"Alternative Suggestion: {nutrition_suggestion.polite_alternative}\n"
            f"Physical Micro-Task: {nutrition_suggestion.physical_micro_task}"
        )
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Please format this nutrition advice:\n{payload}")
        ]

    # Pathway E: Smart L1 — Personalized greeting with parallel context (DB + Memory + Reminders + Search)
    elif l1_context := state.get("l1_context"):
        sub_intent = state.get("triage_sub_intent", "pure_greeting")
        user_msg = state.get("user_input", "Hi")
        print(f"Smart L1 Persona — sub_intent: {sub_intent}")

        if sub_intent == "factual_query":
            task_instruction = (
                "TASK: The user sent a greeting with an embedded health question. "
                "Answer the embedded factual question using the REAL-TIME WEB SEARCH RESULTS provided in the context. "
                "Weave in a warm greeting using the patient's name. "
                "Also proactively mention any medication reminders from TODAY'S MEDICATION REMINDERS section. "
                "Keep the response under 4 sentences. Do NOT mention search or databases. "
                "SELF-CHECK: Is everything you say grounded in the provided context? If not, remove it."
            )
        else:
            task_instruction = (
                "TASK: The user sent a greeting. Respond warmly and proactively using ALL of the patient context provided. "
                "1. Greet them by their FIRST NAME from PATIENT PROFILE. "
                "2. Mention ONE upcoming medication reminder from TODAY'S MEDICATION REMINDERS (if any). "
                "3. Reference ONE relevant long-term memory fact to show you remember them (if available). "
                "4. End with an open question inviting them to share how they're feeling. "
                "Keep the response under 3 sentences. Never sound like a bot. "
                "SELF-CHECK: Only mention facts that appear in the patient context provided. Do not invent anything."
            )

        system_prompt += f"\n\n{task_instruction}"
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"User message: '{user_msg}'\n\nPATIENT CONTEXT:\n{l1_context}")
        ]

    # Pathway B: Conversational Fallback
    elif not assessment:

        print("No new clinical assessment. Using Gemini for conversational follow-up...")
        system_prompt += "\n\nTASK: Respond conversationally based on the RECENT CONVERSATION HISTORY. Do NOT invent medical advice."
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Draft a response based on this recent conversation history:\n{history_str if history_str else 'No history.'}")
        ]
        
    # Pathway C: Clinical Assessment Delivery (Text Only)
    elif assessment and not prescription:
        if assessment.requires_more_info:
            print("Reasoning node requested MORE INFO. Asking missing questions...")
            user_input = state.get("user_input", "the symptoms you mentioned")
            system_prompt += f"\n\nTASK: The clinical AI needs more information. The user just said: '{user_input}'. Formulate a warm, caring message that ACKNOWLEDGES what they just said. Crucially, YOU MUST FORMAT THE QUESTIONS AS A CLEAR NUMBERED LIST OR BULLET POINTS so the user can answer them easily point-by-point. Do NOT give medical advice yet."
            payload = "\n".join([f"- {q}" for q in assessment.missing_info_questions])
        else:
            print("Delivering DeepSeek findings naturally...")
            system_prompt += "\n\nCRITICAL TASK: The underlying clinical AI (DeepSeek) has analyzed the user's symptoms. Translate this assessment into a warm WhatsApp message. Do NOT ask for payment.\nCRITICAL ANTI-HALLUCINATION RULE: DO NOT OUTPUT ANY JSON, DICTIONARIES, OR LISTS. OUTPUT ONLY THE HUMAN-READABLE CONVERSATIONAL MESSAGE."
            payload = (
                f"Assessment:\n{assessment.assessment_summary}\n\n"
                f"Instructions:\n{assessment.triage_instructions}\n\n"
                f"Risks:\n{', '.join(assessment.risks_identified)}"
            )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Clinical data to communicate:\n{payload}")
        ]
        
    # Pathway D: Onboarding Hook & Pay Flow for Prescriptions
    else:
        is_paywall = True
        persona_type = state.get("persona_type", "Coach")
        if persona_type == "Coach":
            hook_strategy = "Use the 'Value/Curiosity' Hook. Format: 'Success! ✅ I have extracted medicines... please complete the ₹20 platform fee below.'"
        else:
            hook_strategy = "Use the 'Safety/Fear' Hook. Format: 'I have found medicines... I noticed an important safety warning... please pay the small platform fee of ₹20 below.'"

        system_prompt += f"\n\nCRITICAL TASK: Function as a Paywall Gate. DO NOT reveal the full advice. {hook_strategy}"
        
        assessment_data = (
            f"Summary: {assessment.assessment_summary}\n"
            f"Instructions: {assessment.triage_instructions}\n"
            f"Risks: {', '.join(assessment.risks_identified)}\n"
            f"Red Flags: {', '.join(assessment.red_flags) if assessment.red_flags else 'None'}"
        )
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=f"Draft the Paywall Hook message based on this hidden assessment:\n{assessment_data}")
        ]
    
    try:
        print("\n--- FINAL MESSAGE GENERATED ---")
        response = await invoke_with_retry(llm, messages)
        # Gemini 2.5 Flash can return content as a list of dicts instead of a plain string
        content_text = response.content
        if isinstance(content_text, list):
            content_text = " ".join([str(c.get("text", "")) for c in content_text if isinstance(c, dict)])
            
        if is_paywall:
            content_text += "\n\n[BUTTON: Pay ₹20 via UPI] [BUTTON: Skip Payment]"
        
        # Write to both final_message (WhatsApp pipeline) and messages (Studio Chat)
        from langchain_core.messages import AIMessage
        return {
            "final_message": str(content_text),
            "messages": [AIMessage(content=str(content_text))],
        }
    except Exception as e:
        logger.error(f"Persona Generation Error: {str(e)}")
        return {"errors": [f"Communicator Error: {str(e)}"]}
