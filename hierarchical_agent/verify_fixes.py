import os
import asyncio
import time
from pprint import pprint
from dotenv import load_dotenv
import sys

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from hierarchical_agent.graph import build_graph

# Load environment variables
load_dotenv()

async def run_test(query):
    print("\n" + "="*50)
    print(f"TESTING QUERY: {query}")
    print("="*50)
    
    app = build_graph()
    
    initial_state = {
        "query": query,
        "messages": [],
        "search_queries": [],
        "search_results": [],
        "final_response": "",
        "ready_signals": 0
    }
    
    start_time = time.time()
    
    async for step in app.astream(initial_state, stream_mode="updates"):
        if not step: continue
        for node_name, state_update in step.items():
            if state_update is None: continue
            duration = time.time() - start_time
            print(f"[{duration:4.2f}s] >>>> Finished Node: {node_name}")
            if isinstance(state_update, dict) and "lane" in state_update:
                print(f"        Lane: {state_update['lane']}")
            
            if isinstance(state_update, dict) and "final_response" in state_update:
                print("\nFINAL RESPONSE:")
                # Handle Windows encoding issues by encoding to UTF-8 and back or just using sys.stdout.buffer
                response_text = state_update["final_response"]
                try:
                    print(response_text)
                except UnicodeEncodeError:
                    print(response_text.encode('ascii', 'ignore').decode('ascii'))
    
    total_duration = time.time() - start_time
    print(f"\nTOTAL DURATION: {total_duration:4.2f}s")
    print("="*50 + "\n")

async def main():
    # 1. Greeting (Should be fast_track and skip search)
    await run_test("Hello! How are you today?")
    
    # 2. General Wellness (Should be fast_track and go to synthesizer_fast)
    await run_test("What are some general tips for maintaining good heart health?")
    
    # 3. Medical Query (Should be deep_reasoning or safety_check and go to synthesizer_deep)
    await run_test("I have a severe headache and I'm taking Lisinopril. Are there any risks?")

if __name__ == "__main__":
    asyncio.run(main())
