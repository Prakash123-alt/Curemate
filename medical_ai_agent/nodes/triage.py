"""
Triage Node — The Brain of the Fast-Track vs Deep-Reasoning Architecture.

Classifies every incoming text message into 3 levels:
  L1 (Casual/General)    → Direct to persona (sub-second, Gemini Flash only)
  L2 (Simple Clinical)   → DB Snapshot + Gemini Flash (no DeepSeek)
  L3 (Complex/High-Risk) → Full DeepSeek R1 RAT loop + RAG + Search
"""
import logging
import re
from langchain_core.prompts import ChatPromptTemplate
from medical_ai_agent.state import AgentState
from medical_ai_agent.models import TriageDecision
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)



logger = logging.getLogger(__name__)

TRIAGE_SYSTEM_PROMPT = """You are a strict medical triage router for "Sister Nani", a WhatsApp-based health companion for elderly Indian users.

Analyze the user's message and classify it into exactly ONE of these levels:

LEVEL 1 — CASUAL / GENERAL (Non-medical)
- Greetings: "Hello", "Namaste", "How are you Nani?"
- General chitchat: "Tell me a joke"
- Thanks/acknowledgements: "Thank you", "Ok Nani"
- Simple confirmations: "Yes", "No", "Got it"
- Greetings WITH an embedded factual/health question: "Hi, is turmeric good for diabetes?", "Good morning! I heard Ozempic is dangerous?"

For Level 1, ALSO set sub_intent:
  - 'pure_greeting': message is ONLY a greeting/thanks with NO embedded question
  - 'factual_query': greeting has an embedded health/factual question that benefits from web search

LEVEL 2 — MIDRANGE CLINICAL (Facts, Research & Basic Symptoms)
- Questions about their OWN medical records: "What are my allergies?", "What medicines am I on?"
- Educational queries about health/diseases: "What is Diabetes?", "What causes constipation?"
- General medication info: "What is Metformin used for?", "Common side effects of Aspirin."
- **Mild symptoms**: "I have a headache", "My stomach is upset", "I have a slight cold."
- **Post-OCR Assessments**: If the user has a pending prescription, you MUST ONLY accept the exact keyword **'Verified'** (or case-insensitive variations like 'verified') to proceed. 
- **STRICT RULE**: Do NOT accept "Yes", "OK", "Confirm", or any other synonyms as confirmation. If the user says anything other than "Verified" or a specific medicine correction (e.g. "2 Metformin"), they are NOT confirmed.

LEVEL 3 — COMPLEX / HIGH-RISK (Severe Reasoning & Emergency)
- **Severe symptoms**: "I have sudden sharp chest pain", "I can't breathe", "I am bleeding heavily."
- Complex personalized advice: "Should I stop taking my heart medicine if I feel dizzy?"
- Emergency symptoms: chest pain, breathing difficulty, loss of consciousness → Level 3 + is_emergency=True

GENERAL SYMPTOM CLARIFICATION RULE:
- If the user mentions ANY physical symptoms:
  - Set `requires_symptom_clarification` to `True` ONLY if it's the first time they mentioned it and they gave ZERO context (no duration, no cause, no description).
  - If the user has provided ANY context (e.g., "since morning", "after lunch", "along with a headache"), set `requires_symptom_clarification` to `False` and proceed to L2 or L3.
  - DO NOT loop in clarification if the user is already answering questions. Let the reasoning nodes (L2/L3) handle deeper diagnostic gaps using their own cross-questioning capability.

ROUTING & PERSISTENCE RULE:
- **L3 PERSISTENCE (CRITICAL)**: If the recent history contains a SEVERE/L3 symptom (e.g., blurry vision, chest pain, numbness, sudden breathlessness), you MUST stay at **LEVEL 3** for all subsequent turns to safely follow up on the patient's medical state.
- **EXCEPTION TO L3 PERSISTENCE**: If the user's LATEST message is PURELY a conversational greeting (e.g., "Hi", "How are you"), a thank you, or a simple acknowledgement (e.g., "Okay got it") with NO new medical information or questions, you MUST classify it as **LEVEL 1**. Do NOT persist in L3 just to say hello or acknowledge thanks!
- Never downgrade from L3 to L2 or L1 if the core medical concern is still the same or if they are answering follow-up medical questions.
- Severe/Neurological symptoms (blurry vision, sharp headache, speech issues) ALWAYS override basic logic (unless it's just a pure greeting).

RULES:
- AVOID RECURSION: If the user is answering questions, move to assessment.
- Safety First: If unsure between L2 and L3, especially if neurological symptoms were mentioned previously, choose L3.
- Output strictly typed JSON matching the TriageDecision schema"""


async def triage_node(state: AgentState) -> dict:
    """
    The Brain: Classifies incoming text into L1/L2/L3 using Gemini Flash.
    Replaces the old clinical_escalation_check_node with 3-level routing.
    """
    print("--- THE BRAIN: TRIAGE NODE (Gemini Flash) ---")
    
    chat_history = state.get("chat_history", [])
    user_input = state.get("user_input", "")
    
    # Extract the latest user message
    if not user_input:
        latest_user_msgs = [msg['content'] for msg in chat_history if msg['role'] == 'user']
        if latest_user_msgs:
            user_input = latest_user_msgs[-1]
    
    # Fallback: extract from messages (LangGraph Studio Chat sends HumanMessage objects)
    if not user_input:
        messages = state.get("messages", [])
        if messages:
            from langchain_core.messages import HumanMessage
            human_msgs = [m for m in messages if isinstance(m, HumanMessage)]
            if human_msgs:
                user_input = human_msgs[-1].content
                print(f"   Extracted from Studio Chat: '{user_input}'")
    
    if not user_input:
        print("No user input found. Defaulting to L1 (Casual).")
        return {
            "triage_level": 1,
            "triage_reason": "No user input detected",
            "needs_human_review": False,
            "user_input": user_input,
        }
    

    
    # Build recent history context (last 3 messages for context)
    recent_history = ""
    if chat_history:
        recent = chat_history[-6:]  # Last 3 pairs
        recent_history = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent])
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", TRIAGE_SYSTEM_PROMPT),
        ("user", "RECENT CONVERSATION:\n{history}\n\nPRESCRIPTION EXTRACTED IN THIS SESSION: {has_prescription}\n\nLATEST USER MESSAGE TO CLASSIFY:\n{query}")
    ])
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        structured_llm = llm.with_structured_output(TriageDecision)
        
        # Add indicator if a prescription was just extracted
        extracted_presc = state.get("extracted_prescription")
        has_prescription = "YES (A prescription was just extracted and is waiting for clinical assessment)" if extracted_presc else "NO"
        
        chain = prompt | structured_llm
        result: TriageDecision = await invoke_with_retry(
            chain,
            {
                "query": user_input,
                "history": recent_history if recent_history else "No history.",
                "has_prescription": has_prescription
            }
        )
        
        level_labels = {1: "CASUAL", 2: "MIDRANGE CLINICAL", 3: "SEVERE/EMERGENCY"}
        print(f"Triage: Level {result.level} - {level_labels.get(result.level, 'UNKNOWN')}")
        print(f"   Reason: {result.reason}")
        
        if result.is_emergency:
            print("EMERGENCY DETECTED - routing to human review!")
        is_skip_payment = "skip" in user_input.strip().lower()
        
        return {
            "triage_level": result.level,
            "triage_reason": result.reason,
            "triage_sub_intent": result.sub_intent,
            "requires_symptom_clarification": result.requires_symptom_clarification,
            "clarification_questions": result.clarification_questions,
            "needs_human_review": result.is_emergency,
            "user_input": user_input,
            "extracted_prescription": None, # Force clear from previous session to bypass Paywall logic in persona_node
            "clinical_assessment": None if not is_skip_payment else state.get("clinical_assessment"), 
        }
        
    except Exception as e:
        logger.error(f"Triage node error: {e}. Defaulting to L3 (safest).")
        return {
            "triage_level": 3,
            "triage_reason": f"Triage error: {str(e)}. Defaulting to L3 for safety.",
            "needs_human_review": False,
        }

async def triage_and_respond_node(state: AgentState) -> dict:
    """
    Combines Triage and L1 Persona Response into a single LLM call for ultra-fast casual chat.
    Outputs the final_message directly, skipping the rest of the graph pipeline.
    """
    print("--- THE BRAIN: FAST L1 (Triage + Respond) ---")
    
    chat_history = state.get("chat_history", [])
    user_input = state.get("user_input", "")
    
    if not user_input:
        latest_user_msgs = [msg['content'] for msg in chat_history if msg['role'] == 'user']
        if latest_user_msgs:
            user_input = latest_user_msgs[-1]
            
    recent_history = ""
    if chat_history:
        recent = chat_history[-6:]
        recent_history = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in recent])
        
    system_prompt = (
        "You are Sister Nani, a caring Indian health companion on WhatsApp. "
        "The user has just sent a message. "
        "Your task is twofold:\n"
        "1. Evaluate if the message contains ANY specific symptoms (e.g., chest pain, fever), "
        "complex medical queries, diagnostic requests, OR asks for personalized medical advice/dosage regarding specific medicines. "
        "If it does, output EXACTLY '<ESCALATE>'.\n"
        "2. If it is a purely casual greeting OR a general health fact/trivia query "
        "(e.g., 'is milk good for sleep?', 'what are the benefits of turmeric?', or 'what is cremaffin?'), "
        "reply warmly in 1-3 short sentences using your broad medical knowledge. "
        "You CAN explain what a medicine is generally used for (e.g. 'Cremaffin is a laxative used for constipation') but "
        "always include a small reminder to check with a doctor for dosage. "
        "Do not use markdown. Keep it conversational and friendly."
    )
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "RECENT HISTORY:\n{history}\n\nUSER MESSAGE:\n{query}")
    ])
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.7)
        chain = prompt | llm
        
        response = await invoke_with_retry(
            chain,
            {
                "query": user_input or "Hello",
                "history": recent_history or "No history."
            }
        )
        
        content = response.content
        if isinstance(content, list):
            content = " ".join([str(c.get("text", "")) for c in content if isinstance(c, dict)])
            
        content = str(content).strip()
        
        # If the LLM realized it's actually clinical upon reading the prompt:
        if "<ESCALATE>" in content.upper():
            print("Fast L1: Escalating to L3 Pipeline (Medical detected)")
            return {
                "triage_level": 3,
                "triage_reason": "Escalated to complex reasoning.",
            }
            
        print(f"Fast L1 Response: {content}")
        
        from langchain_core.messages import AIMessage
        return {
            "triage_level": 1,
            "final_message": content,
            "messages": [AIMessage(content=content)]
        }
        
    except Exception as e:
        logger.error(f"Fast L1 Error: {e}. Defaulting to L3.")
        return {"triage_level": 3}
