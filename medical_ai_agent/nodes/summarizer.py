import logging
from langchain_core.messages import SystemMessage, HumanMessage
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

async def summarizer_node(state: AgentState) -> dict:
    """
    Summarization Node — Optimizes Context Management.
    Condensed long chat histories into a dense context summary to save tokens 
    and maintain clinical coherence in long-running sessions.
    """
    chat_history = state.get("chat_history", [])
    current_summary = state.get("context_summary", "")
    
    # Threshold for summarization (e.g., 15 messages)
    MAX_HISTORY_LENGTH = config.MAX_HISTORY_LENGTH
    
    if len(chat_history) <= MAX_HISTORY_LENGTH:
        return {} # No change needed

    print(f"--- [SUMMARIZER] Chat history exceeds {MAX_HISTORY_LENGTH} messages. Condensing... ---")
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        
        # Format history for summarization
        history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
        
        system_prompt = (
            "You are an expert Medical Context Summarizer. "
            "Your task is to condense the following conversation into a dense, clinically-accurate summary. "
            "Focus on: \n"
            "1. Symptoms mentioned and their progression.\n"
            "2. Medicines discussed (name, dosage if mentioned).\n"
            "3. Any advice or instructions already given by the AI.\n"
            "4. Patient concerns or fears.\n\n"
            "If an existing summary exists, merge this new conversation into it seamlessly. "
            "Keep the summary under 150 words. Do NOT use markdown. Output ONLY the summary text."
        )
        
        payload = f"EXISTING SUMMARY: {current_summary}\n\nNEW CONVERSATION:\n{history_str}"
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=payload)
        ]
        
        response = await invoke_with_retry(llm, messages)
        new_summary = str(response.content).strip()
        
        print(f"--- [SUMMARIZER] Compression complete. New summary length: {len(new_summary)} chars. ---")
        
        # Keep only the last 2 messages for flow/coherence
        truncated_history = chat_history[-2:]
        
        return {
            "context_summary": new_summary,
            "chat_history": truncated_history
        }
        
    except Exception as e:
        logger.error(f"Summarizer node error: {e}")
        # Non-fatal error: return state as is
        return {}
