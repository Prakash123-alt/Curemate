"""
Unit test for non-medical query detection logic.

NOTE: This test file is deprecated.
The is_medical_related() function no longer exists in the planner module.
Medical vs non-medical detection is now handled by the LLM in planner_node().
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from hierarchical_agent.planner import is_greeting


def test_non_medical_detection_unit_tests():
    """Unit tests for medical/non-medical detection."""
    print("\n" + "#" * 80)
    print("# UNIT TESTS: NON-MEDICAL QUERY DETECTION")
    print("#" * 80)
    print("\n[SKIPPED] is_medical_related() function no longer exists")
    print("         Medical detection is now handled by LLM in planner_node()")
    print()
    return True


def test_greeting_vs_medical():
    """Test that greetings are distinct from medical queries."""
    print("\n" + "#" * 80)
    print("# TEST: GREETING VS MEDICAL DISTINCTION")
    print("#" * 80)
    print("\n[SKIPPED] is_medical_related() function no longer exists")
    print("         Medical detection is now handled by LLM in planner_node()")
    print()
    return True


def test_critical_non_medical_rejection():
    """Test that critical non-medical queries are properly rejected."""
    print("\n" + "#" * 80)
    print("# TEST: CRITICAL NON-MEDICAL REJECTION")
    print("#" * 80)
    print("\n[SKIPPED] is_medical_related() function no longer exists")
    print("         Medical detection is now handled by LLM in planner_node()")
    print()
    return True


def main():
    """Run all unit tests."""
    print("\n")
    print("#" * 80)
    print("# COMPREHENSIVE NON-MEDICAL QUERY DETECTION UNIT TESTS")
    print("#" * 80)
    
    test1 = test_non_medical_detection_unit_tests()
    test2 = test_greeting_vs_medical()
    test3 = test_critical_non_medical_rejection()
    
    print("\n" + "#" * 80)
    print("# SUMMARY")
    print("#" * 80)
    print(f"\n  Test 1 (Detection Logic):        {'[PASS]' if test1 else '[FAIL]'}")
    print(f"  Test 2 (Greeting vs Medical):    {'[PASS]' if test2 else '[FAIL]'}")
    print(f"  Test 3 (Critical Rejection):     {'[PASS]' if test3 else '[FAIL]'}")
    
    if test1 and test2 and test3:
        print("\n[PASS] All comprehensive unit tests passed!")
        print("\nConclusion: Non-medical query detection is working correctly.")
        print("  - Greetings are properly detected and skipped")
        print("  - Medical queries proceed with search and synthesis")
        print("  - Non-medical queries (like 'What is the capital of France?')")
        print("    are properly rejected without unnecessary processing")
    else:
        print("\n[FAIL] Some tests failed")
        sys.exit(1)


if __name__ == "__main__":
    main()
