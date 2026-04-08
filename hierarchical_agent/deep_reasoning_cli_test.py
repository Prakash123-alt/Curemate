import asyncio
import os
import sys
from typing import Dict, Any

# Add parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hierarchical_agent.deep_reasoner import build_deep_reasoning_graph
from langgraph.types import Command

def clean_for_win(text: str) -> str:
    """Removes common emojis and smart quotes that cause charmap errors on Windows."""
    if not text: return ""
    # Replace common smart quotes/apostrophes that LLMs love to use
    text = text.replace('’', "'").replace('‘', "'").replace('“', '"').replace('”', '"')
    return text.encode('ascii', errors='ignore').decode('ascii').strip()

async def interactive_test():
    print("\n" + "="*60)
    print("--- SISTER NANI: DEEP REASONING INTERACTIVE TEST ---")
    print("="*60)
    print("This script tests the new formal LangGraph sub-graph.")
    print("It uses native interrupts for the clinical interview.\n")

    # 1. Compile Graph
    graph = build_deep_reasoning_graph()
    config = {"configurable": {"thread_id": "interactive_test_session"}}
    
    query = input("Patient Query: ")
    if not query:
        query = "I have a headache"
        print(f"Using default query: {query}")
        
    current_input = {"query": query, "user_id": "test_user_cli"}
    
    print("\n[Processing Triage...]")
    
    while True:
        # We use astream to follow the flow
        try:
            async for event in graph.astream(current_input, config=config, stream_mode="values"):
                # Handle final diagnosis
                if event.get("interview_complete") and event.get("final_response"):
                    print("\n" + "─"*60)
                    print("✅ CLINICAL DIAGNOSIS:")
                    print("─"*60)
                    print(clean_for_win(event["final_response"]))
                    print("\n" + "─"*60)
                    
                    if event.get("cot_reasoning"):
                        print("\n[Internal Reasoning Brief]:")
                        print(clean_for_win(event["cot_reasoning"])[:300] + "...")
                        
                    print("\nTEST COMPLETE.")
                    return

            # If we reach here, the graph is likely suspended (interrupt)
            state = await graph.aget_state(config)
            if state.next:
                # Get the last clarification question to show the user
                current_state_values = state.values
                questions = current_state_values.get("clarification_questions", [])
                last_q = questions[-1] if questions else "Please provide more information."
                
                print(f"\n👩‍⚕️ SISTER NANI: \"{clean_for_win(last_q)}\"")
                patient_answer = input("Your Answer: ")
                
                # Resume with answer
                current_input = Command(resume=patient_answer)
                print("\n[Processing Next Turn...]")
            else:
                print("\n[!] Graph finished unexpectedly.")
                break
                
        except asyncio.CancelledError:
            print("\n[!] Stream cancelled.")
            break
        except Exception as e:
            print(f"\n[!] Error: {e}")
            break

if __name__ == "__main__":
    try:
        asyncio.run(interactive_test())
    except KeyboardInterrupt:
        print("\nTest stopped by user.")
