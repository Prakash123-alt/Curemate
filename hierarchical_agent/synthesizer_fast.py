import os
from langchain_core.messages import HumanMessage, SystemMessage
from hierarchical_agent.state import AgentState
from hierarchical_agent.llm_client import get_llm

async def synthesizer_fast_node(state: AgentState):
    """
    Lane 1: Fast Synthesizer (~800ms).
    Uses Gemini Flash via Vertex AI for high-speed synthesis of research results.
    
    Also handles non-medical query rejection and greeting responses.
    """
    print("--- LANE 1: FAST SYNTHESIZER (Gemini Flash) ---")
    
    # Prevent duplicate execution if the node runs twice in the graph
    if state.get("synthesizer_fast_done"):
        print("  [Fast Synthesizer] Already executed; skipping duplicate run.")
        return {}

    query = state["query"]
    
    # Check if this is a greeting
    if state.get("is_greeting"):
        greeting_response = "Hi! I'm Sister Nani, your medical AI assistant. How can I help you with medical questions today?"
        print(f"  [Fast Synthesizer] Greeting response: {greeting_response}")
        return {"final_response": greeting_response, "final_message": greeting_response, "synthesizer_fast_done": True}
    
    # Check if this is a non-medical query
    if state.get("is_non_medical"):
        non_medical_message = state.get("non_medical_message", 
            "I'm specialized in medical questions. Please ask about health-related topics.")
        print(f"  [Fast Synthesizer] Non-medical response: {non_medical_message}")
        return {"final_response": non_medical_message, "final_message": non_medical_message, "synthesizer_fast_done": True}
    
    from hierarchical_agent.curemate_memory import memory_bank, context_cache
    
    user_id = state.get("user_id", "default_user")
    patient_profile = memory_bank.load_semantic_profile(user_id)
    
    # Simple symptom fallback for demonstration if not already active in state
    active_symptoms = state.get("active_symptoms", [])
    if not active_symptoms:
        # Just use the query terms generally if empty
        active_symptoms = [query]
        
    guideline = context_cache.query_cache(active_symptoms)
    
    reports = state.get("search_results", [])
    metadata = state.get("hybrid_search_metadata", [])
    
    # Create a structured research context with verification info
    research_context_parts = []
    for i, report in enumerate(reports):
        is_verified = False
        v_source = ""
        if i < len(metadata):
            meta = metadata[i]
            is_verified = meta.get("verified", False)
            v_source = meta.get("verification_source", "")
        
        status = f" [VERIFIED by {v_source}]" if is_verified else ""
        research_context_parts.append(f"Source [{i+1}]{status}: {report}")
    
    research_context = "\n\n".join(research_context_parts)
    
    lane_reason = state.get("lane_reason", "General query")
    
    context = f"### Patient Memory Profile (LTM):\n{patient_profile}\n\n### Clinical Triage Guidelines:\n{guideline}\n\n### Research Findings (Verified Sources Priority):\n{research_context}"
    
    system_prompt = f"""You are Sister Nani, a trusted medical guide. Answer clearly and helpfully.
**For this query:**
Query: {query}
Lane: {lane_reason}
Research Found: {len(reports)} sources
Context Available: Patient Memory Profile & Medical Guidelines

**Your response should:**

1. **Acknowledge the question** — show you understood what they're asking
2. **Provide 3-4 key facts** from the research findings, each with [source]
3. **MANDATORY: Highlight VERIFIED information.** If a source is marked as [VERIFIED by FDA/PubMed], explicitly mention that this info comes from official clinical records or peer-reviewed research.
4. **Reference their known medical history** strictly if applicable based on the Memory Profile.
5. **Apply the provided Clinical Guidelines** for triage logic or next steps.
6. **Include warnings** if any (drug interactions, side effects, when to seek help)
7. **End with next steps** — what should they do now?

**Tone:** Warm, caring, reassuring. Like a friend who knows medicine.

**Length:** ~200 words (detailed but scannable)

**Citations:** MANDATORY — cite every research fact [1], [2], etc.

**Safety:** If ANYTHING could be dangerous, explain clearly.

End with: "💡 For personalized advice, please consult your doctor."
"""
    
    user_prompt = f"Original Query: {query}\n\n{context}\n\nPlease provide the final synthesized response."
    
    from hierarchical_agent.llm_client import get_genai_response
    
    try:
        response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=user_prompt,
            system_instruction=system_prompt,
            temperature=0
        )
        final_text = response.text
    except Exception as e:
        # Fail gracefully: do not crash the entire graph
        print(f"  [Fast Synthesizer ERROR] {e}")
        final_text = (
            "I'm sorry, I'm having trouble generating a response right now. "
            "Please try again in a moment."
        )

    return {"final_response": final_text, "final_message": final_text, "synthesizer_fast_done": True}
