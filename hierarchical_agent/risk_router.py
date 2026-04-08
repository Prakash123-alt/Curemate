import os
import json
import re
from hierarchical_agent.state import AgentState
from hierarchical_agent.llm_client import get_llm

import asyncio

async def risk_router_node(state: AgentState):
    """
    Ultra-fast Risk Router (~200ms).
    Classifies the user query into one of two lanes using Gemini Flash via Vertex AI.
    
    Lanes:
      - fast_track:     Simple health info, greetings, general wellness, vague queries → Fast synthesis
      - safety_check:   Drug interactions, medication safety, emergencies, complex cases → Deep synthesis
    
    NOTE: Deep reasoning (interview + CoT) is now handled by the synthesizers.
    If a query is vague or complex, the synthesizer will detect it and offer
    the deep research environment via [OFFER_DEEP_RESEARCH].
    """
    query = state["query"].strip()
    print(f"!!! DEBUG !!! RISK ROUTER START: {query[:50]}...")
    
    # FAST REGEX BYPASS: Greetings and very short queries don't need LLM routing
    GREETING_PATTERN = r"^(hello|hi|hey|greetings|morning|afternoon|evening|hola|howdy)(\s+.*)?$"
    if re.match(GREETING_PATTERN, query, re.IGNORECASE) or len(query) < 4:
        print("!!! ROUTER: Greeting or simple factual query (no search needed) -> routing to fast_track")
        return {"lane": "fast_track", "lane_reason": "Regex-based greeting detection"}
    
    try:
        system_prompt = """You are a Medical Triage Router. Classify the user's medical query into exactly ONE lane.

LANE DEFINITIONS:
- "fast_track": Clear, specific health info questions, minor issues (scrapes, common cold), general wellness, greetings, "how to" questions with no medication involved, vague or incomplete queries where the user hasn't clearly stated their problem. The synthesizer downstream will handle follow-up questions if needed.
- "safety_check": Drug-drug interactions, medication safety, dosage concerns, side effects, "Can I take X with Y?", questions about specific medications, EMERGENCIES (chest pain, difficulty breathing, stroke symptoms, severe bleeding), complex multi-condition cases with multiple medications.

RULES:
1. If the query mentions ANY specific medication names → "safety_check".
2. If the query mentions emergency symptoms (chest pain, shortness of breath, severe bleeding, stroke signs) → "safety_check".
3. If the query is a simple greeting or clearly non-medical → "fast_track".
4. If the query is vague or general health info → "fast_track".
5. When in doubt between fast_track and safety_check, choose "safety_check" (more cautious).

EXAMPLES:
- "What are the symptoms of diabetes?" → fast_track
- "I have had a fever of 101°F for 2 days" → fast_track
- "I feel bad" → fast_track (synthesizer will ask follow-ups)
- "I have pain" → fast_track (synthesizer will ask follow-ups)
- "What is the dosage of ibuprofen for a headache?" → safety_check
- "Can I take aspirin with blood thinners?" → safety_check
- "I'm having chest pain and shortness of breath" → safety_check

Output ONLY a valid JSON object: {"lane": "...", "reason": "..."}
Do NOT include any extra text, markdown formatting, or code fences."""

        from hierarchical_agent.llm_client import get_genai_response
        
        response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=query,
            system_instruction=system_prompt,
            temperature=0
        )
        
        content = response.text.strip()
        
        # Parse JSON
        match = re.search(r'\{.*\}', content, re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            lane = parsed.get("lane", "safety_check")
            reason = parsed.get("reason", "No reason provided")
        else:
            lane = "safety_check"
            reason = "Failed to parse router response. Defaulting to safest lane."
            
    except asyncio.CancelledError:
        print("!!! RISK ROUTER: Node execution was cancelled !!!")
        raise
    except Exception as e:
        # If the router fails (e.g., missing API key), still proceed with a safe default.
        print(f"  [Risk Router Error]: {e}. Defaulting to fast_track for responsiveness.")
        lane = "fast_track"
        reason = f"Router error: {str(e)}"

    
    # Validate lane value
    valid_lanes = {"fast_track", "safety_check"}
    if lane not in valid_lanes:
        lane = "safety_check"
        reason = f"Invalid lane '{lane}'. Defaulting to safety_check."
    
    print(f"!!! DEBUG !!! RISK ROUTER FINISHED: Lane={lane}")
    
    return {"lane": lane, "lane_reason": reason}
