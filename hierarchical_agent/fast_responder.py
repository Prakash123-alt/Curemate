import os
from langchain_google_vertexai import ChatVertexAI
from langchain_core.messages import HumanMessage, SystemMessage
from hierarchical_agent.state import AgentState

async def fast_responder_node(state: AgentState):
    """
    Lane 1: Fast Track Responder (~<1s).
    Handles simple health questions, greetings, and general wellness queries.
    Uses Gemini Flash via Vertex AI for instant responses without any search.
    """
    print("--- LANE 1: FAST TRACK RESPONDER ---")
    query = state["query"]
    lane_reason = state.get("lane_reason", "General query")
    
    system_prompt = f"""You are Sister Nani's Smart Fast Response Engine.
The Risk Router classified this query as: {lane_reason}

Your job is to provide a CLEAR, HELPFUL, and CLINICAL answer.

STRUCTURE YOUR ANSWER AS:

**Understanding:**
- Brief explanation of what the user asked (1-2 sentences)

**Key Points:**
- 3-4 important facts
- Use simple language, avoid jargon
- Focus on practical, actionable information

**What You Should Know:**
- Any important precautions or warnings
- When to seek medical help

**Next Steps:**
- Practical advice for the user
- When/how to consult a doctor

RULES:
1. BALANCE: Be thorough but still concise (under 150 words total).
2. BE FRIENDLY: Use "you" language. Sound like Sister Nani (warm, caring).
3. SAFETY FIRST: If there's ANY risk, highlight it clearly.
4. Always end with: "💡 For personalized advice, please consult your doctor." """
    
    from hierarchical_agent.llm_client import get_genai_response
    
    try:
        response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=query,
            system_instruction=system_prompt,
            temperature=0.3
        )
        return {"final_response": response.text}
    except Exception as e:
        print(f"  [Fast Responder ERROR] {e}")
        return {"final_response": "I'm sorry, I'm having trouble generating a fast response. Please try again."}
