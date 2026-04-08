import os
from langchain_core.messages import HumanMessage, SystemMessage
from hierarchical_agent.state import AgentState
from hierarchical_agent.llm_client import get_llm

async def synthesizer_node(state: AgentState):
    """
    The Clinical Synthesizer Node (Deep Pass).
    Takes the original query and the distilled research brief,
    and uses Gemini for intensive clinical reasoning.
    
    Also handles non-medical query rejection.
    """
    print("--- LANE 2/3: DEEP SYNTHESIZER (Gemini) ---")
    
    # Prevent duplicate execution if the node runs twice in the graph
    if state.get("synthesizer_deep_done"):
        print("  [Deep Synthesizer] Already executed; skipping duplicate run.")
        return {}

    query = state["query"]
    
    # Check if this is a non-medical query
    if state.get("is_non_medical"):
        non_medical_message = state.get("non_medical_message", 
            "I'm specialized in medical questions. Please ask about health-related topics.")
        return {"final_response": non_medical_message, "synthesizer_deep_done": True}
    
    from hierarchical_agent.curemate_memory import memory_bank, context_cache
    
    user_id = state.get("user_id", "default_user")
    patient_profile = memory_bank.load_semantic_profile(user_id)
    
    # Provide simple symptom heuristics
    active_symptoms = state.get("active_symptoms", [])
    if not active_symptoms:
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
    
    lane = state.get("lane", "deep_reasoning")
    lane_reason = state.get("lane_reason", "Complex clinical query")
    
    context = f"### Patient Long-Term Memory Profile:\n{patient_profile}\n\n### Vertex Cached Guidelines:\n{guideline}\n\n### Research Findings (Verified Sources Priority):\n{research_context}"
    
    system_prompt = f"""You are the Chief Medical Officer AI.
This query has been flagged for: {lane.upper()} - {lane_reason}

Your job is to read the original query, the distilled research brief, and the known Patient Profile and Guidelines, and provide a high-thoroughness clinical synthesis.

CRITICAL: 
1. BE CONCISE. Avoid fluff and clinical wordiness where a simple explanation suffices.
2. YOU MUST CITE YOUR SOURCES using [1], [2] bracketed citations from the Research Findings.
3. MANDATORY: Highlight VERIFIED information. If a source is marked as [VERIFIED by FDA/PubMed], explicitly mention that this info comes from official clinical records or peer-reviewed research.
4. Provide a detailed "References" section at the end based on the Research Findings.
5. YOU MUST strictly base your reasoning on the provided Guidelines, Research Findings, and Patient EHR Memory.
6. ADHERE TO SAFETY: If high risks are detected, prioritize emergency directives.
7. Tone should be professional, authoritative yet empathetic.
"""
    
    user_prompt = f"Original Query: {query}\n\n{context}\n\nPlease provide the final deep clinical synthesis."
    
    from hierarchical_agent.llm_client import get_genai_response
    
    try:
        response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=user_prompt,
            system_instruction=system_prompt,
            temperature=0.3
        )
        final_text = response.text
    except Exception as e:
        print(f"  [Deep Synthesizer ERROR] {e}")
        final_text = (
            "I'm sorry, I'm having trouble generating a response right now. "
            "Please try again in a moment."
        )

    return {"final_response": final_text, "synthesizer_deep_done": True}


