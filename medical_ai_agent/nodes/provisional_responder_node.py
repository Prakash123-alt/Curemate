"""
Provisional Responder Node — The "Triage + Wait" UX handler for deep clinical analysis.

This node runs immediately *before* the deep RAT engine (DeepSeek R1).
It generates an ultra-fast (1-2s) Gemini response to acknowledge the user's complex 
medical query, provide basic safety parameters, and tell them to wait 2-3 minutes 
for the deep analysis to complete.
"""
import logging
from langchain_core.prompts import ChatPromptTemplate
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry

logger = logging.getLogger(__name__)

# Very lightweight system prompt for sub-2-second latency
PROVISIONAL_SYSTEM_PROMPT = """You are "Sister Nani", a caring Indian health companion on WhatsApp. 

The user has just asked a complex medical question that requires deep analysis by your specialized Clinical Brain.
Your task is to generate a short, ultra-fast "Hold Message" (2-3 sentences max).

DIRECTIONS:
1. Briefly sound empathetic and validate their concern.
2. If their message implies immediate severe danger (e.g. they took 10 pills, extreme chest pain), tell them they should consider a hospital NOW while you think.
3. Otherwise, smoothly tell them you are sending their chart to your "Deep Medical Brain" for a thorough safety review and to please wait 2-3 minutes for the final report.
4. Keep the tone warm, respectful (use "beta" or "ji" naturally), and conversational. Do not use markdown.

Example:
"Beta, because you are experiencing swelling with Amlodipine, this needs careful checking against your other medicines. I am sending your chart to my Deep Medical Brain right now. Please sit tight, I'll have the full safety report for you in about 2 minutes!"
"""

async def provisional_responder_node(state: AgentState) -> dict:
    """
    Fast-path node that generates a provisional hold message using Gemini Flash.
    Outputs to the `provisional_message` state key so `api.py` can stream it immediately.
    """
    print("--- GENERATING PROVISIONAL (WAITER) MESSAGE ---")
    
    user_input = state.get("user_input", "")
    if not user_input:
        chat_history = state.get("chat_history", [])
        latest_user_msgs = [msg['content'] for msg in chat_history if msg['role'] == 'user']
        if latest_user_msgs:
            user_input = latest_user_msgs[-1]
            
    if not user_input:
        return {"provisional_message": "Hold on beta, I am asking my deep medical brain to review this. Please wait a moment... 🧠"}
        
    prompt = ChatPromptTemplate.from_messages([
        ("system", PROVISIONAL_SYSTEM_PROMPT),
        ("user", "USER LATEST MESSAGE:\n{query}")
    ])
    
    try:
        # Temperature 0.3 for fast, consistent, slightly conversational but focused responses
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.3)
        chain = prompt | llm
        
        response = await invoke_with_retry(
            chain,
            {"query": user_input}
        )
        
        content = response.content
        if isinstance(content, list):
            content = " ".join([str(c.get("text", "")) for c in content if isinstance(c, dict)])
            
        provisional_msg = str(content).strip()
        print(f"   [Provisional Generated]: {provisional_msg}")
        
        return {"provisional_message": provisional_msg}
        
    except Exception as e:
        logger.error(f"Provisional Responder Node Error: {e}")
        return {"provisional_message": "Beta, this is a complex question! I am sending it to my Deep Medical Brain for a severe safety check. Please give me 2-3 minutes! 🧠"}
