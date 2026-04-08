"""
Proactive Monitoring & Follow-up Node.
Analyzes the clinical context to schedule proactive check-ins with the patient.
"""

from typing import Dict, Any, Optional
from datetime import datetime, timedelta
from hierarchical_agent.state import AgentState

async def proactive_monitor_node(state: AgentState) -> Dict[str, Any]:
    """
    Analyzes the final response and risk level to determine if a proactive 
    follow-up is needed.
    """
    print(">>> NODE: proactive_monitor")
    
    # 1. Skip for non-medical or simple greetings
    if state.get("is_non_medical") or state.get("is_greeting"):
        return {}
        
    final_response = state.get("final_response", "")
    lane = state.get("lane", "")
    deep_complete = state.get("deep_reasoning_complete", False)
    
    follow_up_needed = False
    reason = ""
    hours_to_wait = 0
    
    # 2. Logic based on Risk/Lane
    # If it was a safety check or deep reasoning with high severity
    if lane == "safety_check" or deep_complete:
        if "RED" in final_response or "AMBER" in final_response:
            follow_up_needed = True
            reason = "Monitor for escalation of high-risk symptoms."
            hours_to_wait = 4 if "RED" in final_response else 12
        elif "interaction" in final_response.lower():
            follow_up_needed = True
            reason = "Check for adverse effects after medication change."
            hours_to_wait = 24

    # 3. Logic based on keywords/symptoms
    query_lower = state.get("query", "").lower()
    if any(word in query_lower for word in ["pain", "fever", "breathing", "allergic"]):
        if not follow_up_needed:
            follow_up_needed = True
            reason = f"Follow up on {query_lower[:30]} symptom resolution."
            hours_to_wait = 8

    if follow_up_needed:
        follow_up_time = (datetime.now() + timedelta(hours=hours_to_wait)).isoformat()
        print(f"  [Proactive] Scheduled: {reason} at +{hours_to_wait}h")
        return {
            "follow_up_needed": True,
            "follow_up_reason": reason,
            "follow_up_time": follow_up_time
        }

    return {}
