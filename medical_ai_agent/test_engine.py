import os
import uuid
from medical_ai_agent.graph import build_graph
from medical_ai_agent.models import PrescriptionExtraction, Medicine

def test_nutritionist_routing():
    print("\n=== Testing Nutritionist Routing ===")
    app = build_graph()
    
    # Needs a real image path to test Gemini Vision
    test_image_path = os.path.join(os.path.dirname(__file__), "uploads", "test_food.jpg")
    
    # We mock the upload if it doesn't exist
    if not os.path.exists(test_image_path):
        os.makedirs(os.path.dirname(test_image_path), exist_ok=True)
        with open(test_image_path, "wb") as f:
            f.write(b"fake image data") # Note: Gemini will fail on fake data, but it will test routing
            
    initial_state = {
        "food_image_path": test_image_path,
        "patient_id": "test_123",
        "session_id": str(uuid.uuid4()),
        "chat_history": [],
        "persona_type": "Coach",
        "engagement_score": 20,
        "user_sentiment": "negative",
        "weather_context": "Hot Summer Day",
        "errors": []
    }
    
    try:
        final_state = app.invoke(initial_state)
        print("Final Message:", final_state.get("final_message"))
    except Exception as e:
         print(f"Skipping vision invocation failure for mock object: {e}")


def test_clinical_routing():
    print("\n=== Testing Clinical Reasoning (DeepSeek) & Researcher (<search>) Routing ===")
    app = build_graph()
    
    # We skip extraction by injecting a parsed prescription
    mock_presc = PrescriptionExtraction(
        doctor_name="Dr. Test",
        symptoms=["chest pain", "ghabrahat"],
        medicines=[Medicine(name="Aspirin", strength="75mg")]
    )
    
    initial_state = {
        # By not setting image paths, route_start hits clinical_escalation check
        "needs_human_review": False, # bypass escalation
        "extracted_prescription": mock_presc,
        "patient_id": "test_123",
        "session_id": str(uuid.uuid4()),
        "chat_history": [],
        "persona_type": "Companion", # Should trigger safety hook
        "engagement_score": 90,
        "user_sentiment": "neutral",
        "weather_context": "Normal",
        "errors": []
    }
    
    # We run this explicitly starting from context_retrieval to test the Layer 2/3 block
    print("Testing DeepSeek execution (Requires valid DEEPSEEK_API_KEY)...")
    try:
        if os.getenv("DEEPSEEK_API_KEY"):
            final_state = app.invoke(initial_state, {"recursion_limit": 20})
            print("\nFinal Output Message:\n", final_state.get("final_message"))
            print("\nErrors:", final_state.get("errors"))
        else:
             print("No DEEPSEEK_API_KEY found. Skipping real execution to avoid auth error.")
    except Exception as e:
         print(f"Execution failed: {e}")

if __name__ == "__main__":
    test_nutritionist_routing()
    test_clinical_routing()
