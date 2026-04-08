import sys
import os
import time
from dotenv import load_dotenv
load_dotenv() # Load env before any other imports

import uuid
import logging
from medical_ai_agent.graph import build_graph
from medical_ai_agent.models import PrescriptionExtraction, Medicine

# Disable excessive logging
logging.getLogger("httpx").setLevel(logging.WARNING)

def test_l1_casual():
    print("\n" + "="*50)
    print("TEST 1: LEVEL 1 - Casual Greeting")
    print("="*50)
    app = build_graph()
    
    config = {"configurable": {"thread_id": "test_l1"}}
    initial_state = {
        "user_input": "Namaste Nani, how are you?",
        "chat_history": [],
        "patient_id": "test_user",
        "session_id": "test_l1",
        "errors": []
    }
    
    result = app.invoke(initial_state, config=config)
    print(f"Triage Level: {result.get('triage_level')}")
    print(f"Final Message: {result.get('final_message')}")

def test_l2_midrange():
    print("\n" + "="*50)
    print("TEST 2: LEVEL 2 - Midrange Fact (Gemini Path)")
    print("="*50)
    app = build_graph()
    
    config = {"configurable": {"thread_id": "test_l2"}}
    initial_state = {
        "user_input": "What is IBS and what causes it?",
        "chat_history": [],
        "patient_id": "test_user",
        "session_id": "test_l2",
        "errors": []
    }
    
    # We expect this to route to l2_reasoning
    result = app.invoke(initial_state, config=config)
    print(f"Triage Level: {result.get('triage_level')}")
    # Check if research was triggered
    print(f"Research Query: {result.get('research_query')}")
    print(f"Final Message: {result.get('final_message')}")

def test_l3_complex():
    print("\n" + "="*50)
    print("TEST 3: LEVEL 3 - Complex Symptom (DeepSeek Path)")
    print("="*50)
    app = build_graph()
    
    config = {"configurable": {"thread_id": "test_l3"}}
    initial_state = {
        "user_input": "I have been feeling dizzy and I take Aspirin. Can I take Ibuprofen too?",
        "chat_history": [],
        "patient_id": "test_user",
        "session_id": "test_l3",
        "errors": []
    }
    
    # We expect this to route to reasoning (DeepSeek)
    result = app.invoke(initial_state, config=config)
    print(f"Triage Level: {result.get('triage_level')}")
    print(f"Reason: {result.get('triage_reason')}")
    print(f"Final Message: {result.get('final_message')}")

def test_ocr_turn_based_flow():
    print("\n" + "="*50)
    print("TEST 4: OCR Extraction -> INTERRUPT -> Resume")
    print("="*50)
    app = build_graph()
    thread_id = "test_ocr_flow"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Needs a real image path to trigger OCR path
    test_image_path = os.path.join(os.path.dirname(__file__), "uploads", "test_prescription.jpg")
    if not os.path.exists(test_image_path):
        os.makedirs(os.path.dirname(test_image_path), exist_ok=True)
        import base64
        blank_jpg_b64 = "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
        with open(test_image_path, "wb") as f:
            f.write(base64.b64decode(blank_jpg_b64))

    initial_state = {
        "image_path": test_image_path,
        "user_input": "Here is my prescription.",
        "chat_history": [],
        "patient_id": "test_user",
        "session_id": thread_id,
        "errors": []
    }
    
    print("Starting OCR Path (expecting turn to END after verification)...")
    try:
        # Run until END
        result = app.invoke(initial_state, config=config)
        print("--- First Turn (OCR) Completed ---")
        print(f"Final extracted prescription exists: {result.get('extracted_prescription') is not None}")
        
        # Simulate User Response as a NEW invoke
        print("\nSimulating user reply: 'YES, and I have a slight headache.'")
        second_state = {
            "user_input": "YES, and I have a slight headache.",
            "patient_id": "test_user",
            "session_id": thread_id,
            "errors": []
        }
        
        final_result = app.invoke(second_state, config=config)
        print("--- Second Turn (Clinical) Completed ---")
        print(f"Triage Level of reply: {final_result.get('triage_level')}")
        print(f"Final Message: {final_result.get('final_message')}")
        
    except Exception as e:
        print(f"❌ Execution failed: {e}")

def test_symptom_clarification():
    print("\n" + "="*50)
    print("TEST 5: Symptom Clarification (Diagnostic Interview)")
    print("="*50)
    app = build_graph()
    
    thread_id = f"clarify_{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Turn 1: Initial Symptom
    print("Turn 1: User says 'I have fever since morning.'")
    initial_state = {
        "user_input": "I have fever since morning.",
        "patient_id": "test_user",
        "session_id": thread_id,
        "errors": []
    }
    
    try:
        result1 = app.invoke(initial_state, config=config)
        print(f"Triage Level: {result1.get('triage_level')}")
        print(f"Requires Clarification: {result1.get('requires_symptom_clarification')}")
        print(f"Final Message: {result1.get('final_message')}")
        
        # Turn 2: User Answers
        print("\nTurn 2: User says 'I ate ice cream last night. No leg or stomach pain.'")
        second_state = {
            "user_input": "I ate ice cream last night. No leg or stomach pain.",
            "patient_id": "test_user",
            "session_id": thread_id,
            "errors": []
        }
        
        result2 = app.invoke(second_state, config=config)
        print(f"Triage Level: {result2.get('triage_level')}")
        print(f"Requires Clarification (Turn 2): {result2.get('requires_symptom_clarification')}")
        print(f"Final Message: {result2.get('final_message')}")
        
    except Exception as e:
        print(f"❌ Execution failed: {e}")

def test_severe_symptom_general_clarification():
    print("\n" + "="*50)
    print("TEST 6: Severe Symptom + Generalized Clarification (L3 Path)")
    print("="*50)
    app = build_graph()
    
    thread_id = f"severe_{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Turn 1: Severe but vague symptom
    print("Turn 1: User says 'My vision is getting blurry since an hour.'")
    initial_state = {
        "user_input": "My vision is getting blurry since an hour.",
        "patient_id": "test_user",
        "session_id": thread_id,
        "errors": []
    }
    
    try:
        result1 = app.invoke(initial_state, config=config)
        print(f"Triage Level: {result1.get('triage_level')}")
        print(f"Requires Clarification: {result1.get('requires_symptom_clarification')}")
        print(f"Clarification Questions: {result1.get('clarification_questions')}")
        print(f"Final Message: {result1.get('final_message')}")
        
        # Turn 2: User Provides Details
        print("\nTurn 2: User says 'I ate normal lunch. I have a sharp headache too. No stomach pain.'")
        second_state = {
            "user_input": "I ate normal lunch. I have a sharp headache too. No stomach pain.",
            "patient_id": "test_user",
            "session_id": thread_id,
            "errors": []
        }
        
        result2 = app.invoke(second_state, config=config)
        print(f"Triage Level: {result2.get('triage_level')}")
        print(f"Final Message: {result2.get('final_message')}")
        
    except Exception as e:
        print(f"❌ Execution failed: {e}")

def test_multi_symptom_escalation():
    print("\n" + "="*50)
    print("TEST 7: Multi-Symptom Escalation (L2 -> L3 via Details)")
    print("="*50)
    app = build_graph()
    
    thread_id = f"escalate_{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Turn 1: Mild symptom (routes to L2 + Clarification)
    print("Turn 1: User says 'I have a slight cough.'")
    initial_state = {
        "user_input": "I have a slight cough.",
        "patient_id": "test_user",
        "session_id": thread_id,
        "errors": []
    }
    
    try:
        result1 = app.invoke(initial_state, config=config)
        print(f"Triage Level: {result1.get('triage_level')}")
        print(f"Final Message: {result1.get('final_message')}")
        
        # Turn 2: User adds dangerous symptoms in reply
        print("\nTurn 2: User says 'It started after I ate spicy food, but now my chest feels very tight and I can't breathe well.'")
        second_state = {
            "user_input": "It started after I ate spicy food, but now my chest feels very tight and I can't breathe well.",
            "patient_id": "test_user",
            "session_id": thread_id,
            "errors": []
        }
        
        result2 = app.invoke(second_state, config=config)
        print(f"Triage Level of reply: {result2.get('triage_level')}")
        print(f"Final Message: {result2.get('final_message')}")
        
    except Exception as e:
        print(f"❌ Execution failed: {e}")

def test_reasoning_driven_clarification():
    print("\n" + "="*50)
    print("TEST 8: Reasoning-Driven Clarification (L3 Requesting More Info)")
    print("="*50)
    app = build_graph()
    
    thread_id = f"deep_clarify_{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Turn 1: Specific but complex symptom requiring clinical depth
    print("Turn 1: User says 'I have a weird rash on my arm after taking my new heart meds.'")
    initial_state = {
        "user_input": "I have a weird rash on my arm after taking my new heart meds.",
        "patient_id": "test_user",
        "session_id": thread_id,
        "errors": []
    }
    
    try:
        # We expect L3 to be triggered, and L3 might want more info about the rash
        result = app.invoke(initial_state, config=config)
        print(f"Triage Level: {result.get('triage_level')}")
        print(f"Requires More Info (from reasoning): {result.get('clinical_assessment').requires_more_info if result.get('clinical_assessment') else 'N/A'}")
        print(f"Final Message: {result.get('final_message')}")
        
    except Exception as e:
        print(f"❌ Execution failed: {e}")

def test_dynamic_symptom_clarification():
    print("\n" + "="*50)
    print("TEST 9: Dynamic Symptom + Answering Follow-up")
    print("="*50)
    app = build_graph()
    
    thread_id = f"dynamic_symptom_{int(time.time())}"
    config = {"configurable": {"thread_id": thread_id}}
    
    # Turn 1: Dynamic Symptom
    print("Turn 1: User says 'My left ear has been ringing very loudly since I woke up today.'")
    initial_state = {
        "user_input": "My left ear has been ringing very loudly since I woke up today.",
        "patient_id": "test_user",
        "session_id": thread_id,
        "errors": []
    }
    
    try:
        result1 = app.invoke(initial_state, config=config)
        print(f"Triage Level: {result1.get('triage_level')}")
        print(f"Final Message (Follow-up Question): \n{result1.get('final_message')}")
        
        # Turn 2: User answers the follow-up
        print("\nTurn 2: User answers 'It is a high-pitched sound. No dizziness, just annoying. I am not taking any medicines.'")
        second_state = {
            "user_input": "It is a high-pitched sound. No dizziness, just annoying. I am not taking any medicines.",
            "patient_id": "test_user",
            "session_id": thread_id,
            "errors": []
        }
        
        result2 = app.invoke(second_state, config=config)
        print(f"Final Message (Assessment): \n{result2.get('final_message')}")
        
    except Exception as e:
        print(f"❌ Execution failed: {e}")

if __name__ == "__main__":
    print("Medical AI Agent - Phase 2 Integrated Tester")
    
test_l1_casual()
test_l2_midrange()
test_l3_complex()
test_ocr_turn_based_flow()
test_symptom_clarification()
test_severe_symptom_general_clarification()
test_multi_symptom_escalation()
test_reasoning_driven_clarification()
test_dynamic_symptom_clarification()
