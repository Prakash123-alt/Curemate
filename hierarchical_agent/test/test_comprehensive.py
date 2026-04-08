"""
Comprehensive Test Suite for CureMate AI Agent

Tests all major components:
- Hybrid Medical Search (DuckDuckGo, FDA, RxNav, PubMed)
- Graph Flow (Risk Router, Planner, Synthesizer, Quality Monitor)
- Deep Reasoning (Triage, Interview, Diagnosis)
- Proactive Monitoring
- Memory System
"""
import asyncio
import sys
import os
import codecs
from dotenv import load_dotenv

# Fix Windows console encoding
if sys.platform == "win32":
    try:
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, 'strict')
        if hasattr(sys.stderr, 'buffer'):
            sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, 'strict')
    except Exception:
        pass

# Go up 3 levels: test/ → hierarchical_agent/ → project_root/
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from hierarchical_agent.hybrid_medical_search import HybridMedicalSearch
from hierarchical_agent.config import HybridSearchConfig
from hierarchical_agent.graph import get_graph_builder
from hierarchical_agent.proactive_monitor import proactive_monitor_node

load_dotenv()

class TestResults:
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.tests = []
    
    def add_result(self, name, passed, message=""):
        self.tests.append({"name": name, "passed": passed, "message": message})
        if passed:
            self.passed += 1
        else:
            self.failed += 1
    
    def print_summary(self):
        print("\n" + "="*60)
        print("TEST SUMMARY")
        print("="*60)
        print(f"Total Tests: {len(self.tests)}")
        print(f"Passed: {self.passed}")
        print(f"Failed: {self.failed}")
        print(f"Success Rate: {self.passed/len(self.tests)*100:.1f}%")
        
        if self.failed > 0:
            print("\nFailed Tests:")
            for test in self.tests:
                if not test["passed"]:
                    print(f"  ❌ {test['name']}: {test['message']}")
        
        print("="*60)
        return self.failed == 0

results = TestResults()

async def test_configuration():
    """Test API configuration"""
    print("\n" + "="*60)
    print("TEST 1: Configuration")
    print("="*60)
    
    status = HybridSearchConfig.get_status()
    
    # Check essential APIs
    fda_configured = status["fda"]["configured"]
    pubmed_configured = status["pubmed"]["configured"]
    rxnav_configured = status["rxnav"]["configured"]
    ddg_configured = status["duckduckgo"]["configured"]
    
    print(f"FDA: {'✅' if fda_configured else '❌'}")
    print(f"PubMed: {'✅' if pubmed_configured else '❌'}")
    print(f"RxNav: {'✅' if rxnav_configured else '❌'}")
    print(f"DuckDuckGo: {'✅' if ddg_configured else '❌'}")
    
    all_configured = fda_configured and pubmed_configured and rxnav_configured and ddg_configured
    results.add_result("Configuration", all_configured, "Missing essential APIs")

async def test_hybrid_search():
    """Test hybrid medical search - verifies search executes without errors"""
    print("\n" + "="*60)
    print("TEST 2: Hybrid Medical Search")
    print("="*60)
    
    search = HybridMedicalSearch()
    
    test_cases = [
        ("aspirin side effects", "general"),
        ("metformin", "drug_interaction"),
        ("diabetes treatment", "pubmed"),
        ("ibuprofen recall", "fda_alert")
    ]
    
    all_passed = True
    for query, search_type in test_cases:
        print(f"\n>>> Query: '{query}' (type: {search_type})")
        try:
            results_list = await search.search(query, search_type)
            # Pass if search executes without exception (results may be 0 due to rate limiting)
            passed = True
            print(f"  Results: {len(results_list)}")
            print(f"  Status: ✅ (search executed successfully)")
            results.add_result(f"Search: {query}", True)
        except Exception as e:
            print(f"  Error: {e}")
            all_passed = False
            results.add_result(f"Search: {query}", False, str(e))
    
    return all_passed

async def test_graph_nodes():
    """Test individual graph nodes"""
    print("\n" + "="*60)
    print("TEST 3: Graph Nodes")
    print("="*60)
    
    from hierarchical_agent.risk_router import risk_router_node
    from hierarchical_agent.planner import planner_node
    
    # Test Risk Router
    print("\n>>> Risk Router")
    try:
        state = {"query": "I have chest pain"}
        result = await risk_router_node(state)
        lane = result.get("lane")
        passed = lane in ["fast_track", "safety_check"]
        print(f"  Lane: {lane} - {'✅' if passed else '❌'}")
        results.add_result("Risk Router", passed)
    except Exception as e:
        print(f"  Error: {e}")
        results.add_result("Risk Router", False, str(e))
    
    # Test Planner
    print("\n>>> Planner")
    try:
        state = {"query": "What are the side effects of metformin?"}
        result = await planner_node(state)
        queries = result.get("search_queries", [])
        passed = len(queries) > 0
        print(f"  Queries: {len(queries)} - {'✅' if passed else '❌'}")
        results.add_result("Planner", passed)
    except Exception as e:
        print(f"  Error: {e}")
        results.add_result("Planner", False, str(e))

async def test_proactive_monitor():
    """Test proactive monitoring"""
    print("\n" + "="*60)
    print("TEST 4: Proactive Monitoring")
    print("="*60)
    
    test_cases = [
        {
            "name": "RED Alert",
            "state": {
                "query": "I have severe dizziness",
                "lane": "safety_check",
                "final_response": "RED ALERT: Severe dizziness..."
            },
            "expected_followup": True
        },
        {
            "name": "General Question",
            "state": {
                "query": "What are the benefits of exercise?",
                "lane": "fast_track",
                "final_response": "Exercise has many benefits..."
            },
            "expected_followup": False
        }
    ]
    
    for test_case in test_cases:
        print(f"\n>>> {test_case['name']}")
        try:
            result = await proactive_monitor_node(test_case["state"])
            followup = result.get("follow_up_needed", False)
            passed = followup == test_case["expected_followup"]
            print(f"  Follow-up: {followup} (expected: {test_case['expected_followup']}) - {'✅' if passed else '❌'}")
            results.add_result(f"Proactive: {test_case['name']}", passed)
        except Exception as e:
            print(f"  Error: {e}")
            results.add_result(f"Proactive: {test_case['name']}", False, str(e))

async def test_full_agent():
    """Test full agent flow"""
    print("\n" + "="*60)
    print("TEST 5: Full Agent Flow")
    print("="*60)
    
    graph_builder = get_graph_builder()
    app = graph_builder.compile()
    
    test_query = "What are the side effects of aspirin?"
    
    print(f"\n>>> Query: '{test_query}'")
    
    initial_state = {
        "query": test_query,
        "user_id": "test_user",
        "lane": "fast_track"
    }
    
    config = {
        "configurable": {
            "thread_id": "test_comprehensive_001"
        }
    }
    
    try:
        final_state = await app.ainvoke(initial_state, config=config)
        
        response = final_state.get("final_response", "")
        search_results = final_state.get("search_results", [])
        
        # Pass if response is generated (search may return 0 due to rate limiting)
        passed = len(response) > 0
        print(f"  Response: {len(response)} chars - {'✅' if passed else '❌'}")
        print(f"  Search Results: {len(search_results)} (may be 0 due to API rate limits)")
        
        results.add_result("Full Agent Flow", passed, "No response generated" if not passed else "")
    except Exception as e:
        print(f"  Error: {e}")
        results.add_result("Full Agent Flow", False, str(e))

async def run_all_tests():
    """Run all tests"""
    print("="*60)
    print("CUREMATE AI - COMPREHENSIVE TEST SUITE")
    print("="*60)
    
    try:
        await test_configuration()
        await test_hybrid_search()
        await test_graph_nodes()
        await test_proactive_monitor()
        await test_full_agent()
        
        success = results.print_summary()
        
        return 0 if success else 1
        
    except KeyboardInterrupt:
        print("\n\n⚠️ Tests interrupted by user")
        return 130
    except Exception as e:
        print(f"\n\n❌ Fatal error: {type(e).__name__}: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit_code = asyncio.run(run_all_tests())
    sys.exit(exit_code)
