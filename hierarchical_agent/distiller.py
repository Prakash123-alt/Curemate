import os
from langchain_core.messages import HumanMessage, SystemMessage
from hierarchical_agent.state import AgentState
from hierarchical_agent.llm_client import get_llm

async def distiller_node(state: AgentState):
    """
    The Research Distiller Node (Fast Pass).
    Uses ultra-fast Gemini 2.0 Flash via Vertex AI to synthesize raw search snippets 
    into a clean "Research Brief". This reduces the 'thinking' load for synthesizers.
    """
    print("---DISTILLER: Synthesis of Raw Search Results (via Vertex AI)---")
    
    reports = state.get("search_results", [])
    if not reports:
        return {"search_results": ["No information found."]}
    
    context = "\n\n".join(reports)
    
    system_prompt = """You are a Medical Research Distiller. 
Your job is to read multiple raw search snippets and organize them into a structured, technical Research Brief.

Rules:
1. Group related facts (e.g., Side Effects, Dosage, Contraindications).
2. Keep ALL source URLs. Every fact MUST be followed by its source URL in square brackets.
3. Remove redundant or irrelevant information.
4. Keep the terminology clinical and precise.
5. Your output will be read by a Chief Medical Officer. Make it dense and factual.

Example Format:
### [Category]
- Fact A [URL 1]
- Fact B [URL 2]
"""
    
    user_prompt = f"### Raw Search Data:\n{context}\n\n### Distilled Research Brief:"
    
    try:
        from hierarchical_agent.llm_client import get_genai_response
        
        response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=user_prompt,
            system_instruction=system_prompt,
            temperature=0
        )
        
        # We replace the raw search_results list with a single distilled report
        return {"search_results": [response.text]}

    except Exception as e:
        print(f"  [Distiller ERROR] {e}")
        # Fall back to raw search results (or a safe note) so the pipeline can continue.
        if reports:
            return {"search_results": reports}
        return {"search_results": ["Unable to distill search results at this time."]}
