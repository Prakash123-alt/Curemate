import asyncio
import os
import json
from unittest.mock import AsyncMock, patch
from hierarchical_agent.planner import planner_node

async def test_planner():
    # Mock LLM response for "snake" query
    mock_llm_response = AsyncMock()
    mock_llm_response.content = json.dumps({
        "is_medical": True,
        "is_emergency": False,
        "queries": ["venomous vs poisonous snakes", "snake bite first aid", "identifying venomous snakes"],
        "rejection_message": ""
    })

    # Mock state
    state = {"query": "is snake is venomus or poisnose"}

    print("Testing medical query (snake)...")
    with patch("hierarchical_agent.planner.get_llm") as mock_get_llm:
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = mock_llm_response
        mock_get_llm.return_value = mock_llm
        
        result = await planner_node(state)
        print(f"Result: {json.dumps(result, indent=2)}")
        assert result["search_queries"] == ["venomous vs poisonous snakes", "snake bite first aid", "identifying venomous snakes"]
        assert result["is_non_medical"] == False

    # Mock LLM response for non-medical query
    mock_llm_response_non_medical = AsyncMock()
    mock_llm_response_non_medical.content = json.dumps({
        "is_medical": False,
        "is_emergency": False,
        "queries": [],
        "rejection_message": "I specialize in medical health. For information about car engines, please consult an automotive expert."
    })

    state_non_medical = {"query": "how to change car oil"}
    print("\nTesting non-medical query (car oil)...")
    with patch("hierarchical_agent.planner.get_llm") as mock_get_llm:
        mock_llm = AsyncMock()
        mock_llm.ainvoke.return_value = mock_llm_response_non_medical
        mock_get_llm.return_value = mock_llm
        
        result = await planner_node(state_non_medical)
        print(f"Result: {json.dumps(result, indent=2)}")
        assert result["is_non_medical"] == True
        assert "medical health" in result["non_medical_message"]

    # Test greeting (local pre-check)
    state_greeting = {"query": "Hello!"}
    print("\nTesting greeting (pre-check)...")
    result = await planner_node(state_greeting)
    print(f"Result: {json.dumps(result, indent=2)}")
    assert result["is_greeting"] == True
    assert result["search_queries"] == []

if __name__ == "__main__":
    asyncio.run(test_planner())
