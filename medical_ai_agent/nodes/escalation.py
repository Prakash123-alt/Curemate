import logging
from langchain_core.prompts import ChatPromptTemplate
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

class EscalationCheck(BaseModel):
    is_emergency: bool = Field(description="True if the user is mentioning severe symptoms like active chest pain, ghabrahat, severe breathing issues, sweating, or unbearable pain.")
    reason: str = Field(description="Brief reason for the escalation decision.")

async def clinical_escalation_check_node(state: AgentState) -> dict:
    """
    Phase 10: Clinical Escalation Router
    Reads the latest text message and uses strictly-typed generation to determine 
    if the payload must bypass the chatbot and hit DeepSeek/Triage immediately.
    """
    print("--- LAYER 10: CLINICAL ESCALATION CHECK ---")
    
    chat_history = state.get("chat_history", [])
    if not chat_history:
        return {"needs_human_review": False}
        
    latest_user_msgs = [msg['content'] for msg in chat_history if msg['role'] == 'user']
    if not latest_user_msgs:
        return {"needs_human_review": False}
        
    latest_query = latest_user_msgs[-1]
    
    system_prompt = """You are a strict clinical triage router.
    Analyze the following user message. 
    If the user mentions severe, potentially life-threatening symptoms (e.g., severe chest pain, extreme 'ghabrahat' (anxiety/palpitations), profuse sweating, inability to breathe, or loss of consciousness), you must flag it as an emergency.
    Do NOT flag general inquiries or mild symptoms (e.g. minor headache, general questions, cold) as emergencies.
    You must output a strictly formatted JSON response based on your decision.
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "User Message: {query}")
    ])
    
    try:
        llm = get_gemini_llm()
        structured_llm = llm.with_structured_output(EscalationCheck)
        
        chain = prompt | structured_llm
        result = await chain.ainvoke({"query": latest_query})
        
        if result.is_emergency:
            print(f"🚨 ESCALATION TRIGGERED: {result.reason}")
            # By setting this flag, we can tell LangGraph to route directly to HITL or DeepSeek
            return {"needs_human_review": True}
        
        print("No severe escalation triggers detected in text.")
        return {"needs_human_review": False}
        
    except Exception as e:
        logger.error(f"Escalation router error: {e}")
        return {"errors": [f"Escalation Check Error: {str(e)}"]}
