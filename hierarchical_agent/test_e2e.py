import asyncio
import os
import sys

# Add parent directory to sys.path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hierarchical_agent.graph import build_graph
from hierarchical_agent.state import AgentState
from langchain_core.messages import HumanMessage

async def main():
    print("\n" + "="*50)
    print("--- SISTER NANI: E2E SYSTEM TEST ---")
    print("="*50 + "\n")
    
    # 1. Initialize the Graph
    print("[1/3] Compiling Agent Graph...")
    app = build_graph()
    
    # 2. Define the Test Query (Medical Safety Case)
    user_query = "Can I take Ibuprofen if I have a stomach ulcer?"
    print(f"[2/3] Processing Query: \"{user_query}\"")
    
    config = {"configurable": {"thread_id": "test_session_e2e_1"}}
    initial_state = {
        "query": user_query,
        "user_id": "test_user_001",
        "messages": [HumanMessage(content=user_query)]
    }
    
    # 3. Invoke the Graph
    print("[3/3] Invoking Graph Nodes...")
    try:
        final_state = await app.ainvoke(initial_state, config=config)
        
        print("\n" + "-"*50)
        print("FINAL RESPONSE:")
        print("-"*50)
        if "final_response" in final_state:
            print(final_state["final_response"])
        else:
            print("Error: No final_response found in state.")
            print("Full State Keys:", final_state.keys())
            
        print("\n" + "-"*50)
        print("LANE CLASSIFICATION:", final_state.get("lane", "Unknown"))
        print("-"*50 + "\n")
        
    except Exception as e:
        print(f"\n[CRITICAL ERROR] Graph Execution Failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    asyncio.run(main())
