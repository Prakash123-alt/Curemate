# test_hierarchical_integration.py

## Overview
Integration test suite for the Hierarchical Agent flow. Tests the complete end-to-end pipeline with various query types and validates that optimizations are working correctly.

## Test Classes

### TestFlowScenarios
Tests different user query scenarios:
- **test_greeting_flow**: Verifies greeting detection skips search pipeline
- **test_simple_medical_query_flow**: Tests basic medical query handling
- **test_medication_query_flow**: Validates medication safety query routing
- **test_emergency_query_flow**: Tests emergency query handling with deep reasoning

### TestGraphCompilation
Validates graph structure:
- **test_graph_compiles**: Ensures the optimized graph builds successfully
- **test_graph_nodes_present**: Confirms all required nodes exist (risk_router, planner, batch_search, join_searches, distiller, final_barrier, synthesizer_fast, synthesizer_deep)

### TestOptimizationsValidation
Verifies performance optimizations:
- **test_llm_client_pooling_active**: Tests LLM client caching for connection reuse
- **test_greeting_detection_optimization**: Validates greeting detection to avoid unnecessary LLM calls

### TestPerformanceInfo
Documents theoretical performance improvements:
- Estimates speedup from various optimizations (15-70% depending on query type)

## Running Tests

```bash
# Run all tests
python hierarchical_agent/test/test_hierarchical_integration.py

# Run specific test class with pytest
pytest test_hierarchical_integration.py::TestFlowScenarios -v

# Run specific test
pytest test_hierarchical_integration.py::TestOptimizationsValidation::test_llm_client_pooling_active -v
```

## Key Features Tested

1. **Greeting Optimization**: Fast-path for greetings (50-70% faster)
2. **LLM Client Pooling**: Connection reuse (15-30% speedup)
3. **Query Deduplication**: Skip duplicate searches (10-20% speedup)
4. **Batch Search**: Parallel execution (5-10% speedup)
5. **Graph Structure**: All nodes properly configured

## Notes

- Uses `sys.modules` mocking to avoid hanging imports from `langchain_google_vertexai`
- Tests are designed to run without API keys by mocking LLM clients
- All tests pass with the current implementation
