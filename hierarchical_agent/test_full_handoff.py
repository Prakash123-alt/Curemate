import asyncio
import os
import sys
from typing import Dict, Any

# Add parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hierarchical_agent.graph import build_graph
from hierarchical_agent.deep_reasoner import build_deep_reasoning_graph
from langgraph.types import Command
from langchain_core.messages import HumanMessage

def clean_for_win(text: str) -> str:
    if not text: return ""
    text = text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    return text.encode('ascii', errors='ignore').decode('ascii').strip()

async def test_full_handoff():
    print("\n" + "="*60)
    print("--- SISTER NANI: FULL HANDOFF VERIFICATION ---")
    print("="*60)
    
    main_graph = build_graph()
    dr_graph = build_deep_reasoning_graph()
    
    # Use a vague query to force the interview loop
    query = "Sister Nani, my chest has been feeling a bit strange lately."
    user_id = "test_user_handoff"
    thread_id = "handoff_thread_123"
    
    print(f"\n[1/3] Running Main Graph with query: \"{query}\"")
    
    initial_state = {
        "query": query,
        "user_id": user_id,
        "messages": [HumanMessage(content=query)]
    }
    
    config = {"configurable": {"thread_id": thread_id}}
    
    # 1. Run Main Graph
    main_result = await main_graph.ainvoke(initial_state, config=config)
    
    print(f"LANE: {main_result.get('lane')}")
    print(f"ACTIVATE DEEP ENV: {main_result.get('activate_deep_env')}")
    
    if main_result.get("activate_deep_env"):
        print("\n[2/3] SUCCESS: Main flow flagged query for Deep Reasoning!")
        print("Transitioning to Deep Reasoning Sub-Graph...")
        
        dr_config = {"configurable": {"thread_id": f"dr_{thread_id}"}}
        dr_initial_state = {
            "query": query,
            "user_id": user_id
        }
        
        # 2. Start Sub-Graph
        print("\n[Processing Triage...]")
        await dr_graph.ainvoke(dr_initial_state, config=dr_config)
        dr_state_1 = await dr_graph.aget_state(dr_config)
        
        if dr_state_1.next:
            # INTERVIEW PATH
            question = dr_state_1.tasks[0].interrupts[0].value
            print(f"AGENT QUESTION 1: \"{clean_for_win(question)}\"")
            
            # 3. Resume Sub-Graph
            answer = "It's like a dull pressure in the center, mostly when I walk fast."
            print(f"\n[3/3] Resuming with answer: \"{answer}\"")
            
            await dr_graph.ainvoke(Command(resume=answer), config=dr_config)
            dr_state_final = await dr_graph.aget_state(dr_config)
            
            if dr_state_final.next:
                next_q = dr_state_final.tasks[0].interrupts[0].value
                print(f"AGENT FOLLOW-UP: \"{clean_for_win(next_q)}\"")
            else:
                resp = dr_state_final.values.get("final_response", "")
                cot = dr_state_final.values.get("cot_reasoning", "")
                if cot: print(f"\nREASONING:\n{clean_for_win(cot)}")
                print(f"\nFINAL CLINICAL DIAGNOSIS:\n{clean_for_win(resp)}")
        else:
            # FAST-PATH DIAGNOSIS
            print("\n[Triage] Enough info already! Proceeding to immediate diagnosis.")
            resp = dr_state_1.values.get("final_response", "")
            cot = dr_state_1.values.get("cot_reasoning", "")
            if cot: print(f"\nREASONING:\n{clean_for_win(cot)}")
            print(f"\nFINAL CLINICAL DIAGNOSIS:\n{clean_for_win(resp)}")
    else:
        print("\n[!] ERROR: Main flow did not flag query for deep reasoning.")

if __name__ == "__main__":
    asyncio.run(test_full_handoff())
