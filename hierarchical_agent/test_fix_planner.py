import asyncio
import json
from hierarchical_agent.planner import planner_node
from hierarchical_agent.state import AgentState

async def test_planner():
    state = AgentState(query="What is a fever?")
    # Mocking the state as a dict for simplicity in the test
    result = await planner_node({"query": "What is a fever?"})
    print("Planner Result (Simple):", json.dumps(result, indent=2))
    
    result_non_med = await planner_node({"query": "Who is the president of the US?"})
    print("Planner Result (Non-Med):", json.dumps(result_non_med, indent=2))

if __name__ == "__main__":
    asyncio.run(test_planner())
