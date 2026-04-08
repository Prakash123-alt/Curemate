import os
import uuid
import sys
from medical_ai_agent.graph import build_graph
from medical_ai_agent.models import PrescriptionExtraction, Medicine

def run_nutritionist_test():
    print("\n" + "="*50)
    print("TEST 1: Nani Nutritionist (Vision Node Routing)")
    print("="*50)
    
    if not os.getenv("GEMINI_API_KEY") and not os.getenv("GOOGLE_API_KEY"):
         print("❌ ERROR: Please set GEMINI_API_KEY in your environment or .env file to test the Vision node.")
         return
         
    app = build_graph()
    
    # Needs a real image path to test Gemini Vision
    test_image_path = os.path.join(os.path.dirname(__file__), "uploads", "test_food.jpg")
    
    # We mock the upload if it doesn't exist
    if not os.path.exists(test_image_path):
        os.makedirs(os.path.dirname(test_image_path), exist_ok=True)
        # Create a tiny 1x1 white pixel JPEG for Gemini to process (prevents bad file errors)
        import base64
        blank_jpg_b64 = "/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA="
        with open(test_image_path, "wb") as f:
            f.write(base64.b64decode(blank_jpg_b64)) 
            
    initial_state = {
        "food_image_path": test_image_path,
        "patient_id": "test_123",
        "session_id": str(uuid.uuid4()),
        "chat_history": [],
        "persona_type": "Coach", # Expected physical task: 5 min desk stretches
        "engagement_score": 20, # Expected engagement strategy: Empathy, low tasks
        "user_sentiment": "negative",
        "weather_context": "Hot Summer Day", # Expected context strategy: Hydration
        "errors": []
    }
    
    print(f"State inputs:")
    print(f"- Persona: {initial_state['persona_type']}")
    print(f"- Sentiment: {initial_state['user_sentiment']}")
    print(f"- Weather: {initial_state['weather_context']}\n")
    
    try:
        final_state = app.invoke(initial_state)
        print("✅ SUCCESS: Output Message:\n")
        print(final_state.get("final_message"))
    except Exception as e:
         print(f"❌ Error during Nutritionist execution: {e}")


def run_clinical_research_test():
    print("\n" + "="*50)
    print("TEST 2: Clinical Engine & Researcher Node (<search> routing)")
    print("="*50)
    
    if not os.getenv("DEEPSEEK_API_KEY"):
         print("❌ ERROR: Please set DEEPSEEK_API_KEY in your environment or .env file to test the DeepSeek engine.")
         return
         
    app = build_graph()
    
    # We inject a mock parsed prescription
    mock_presc = PrescriptionExtraction(
        doctor_name="Dr. Test",
        symptoms=["severe chest pain", "sweating", "left arm numbness"],
        medicines=[Medicine(name="Aspirin", strength="75mg")]
    )
    
    initial_state = {
        "needs_human_review": False, 
        "extracted_prescription": mock_presc,
        "patient_id": "test_123",
        "session_id": str(uuid.uuid4()),
        "chat_history": [{"role": "user", "content": "Tell me about the latest new 2026 treatments for my heart pain."}],
        "persona_type": "Companion", 
        "engagement_score": 90,
        "user_sentiment": "neutral",
        "weather_context": "Normal",
        "errors": []
    }
    
    print("Testing DeepSeek execution and Researcher RAG loop...")
    try:
        # recursion_limit higher to allow loops for the Researcher
        final_state = app.invoke(initial_state, {"recursion_limit": 20})
        
        # Determine if it actually routed through researcher
        did_research = final_state.get("research_results") is not None
        print(f"Researcher node triggered via `<search>` tag: {did_research}")
        
        print("\n✅ SUCCESS: Final Output Message:\n")
        print(final_state.get("final_message"))
        
        if final_state.get("errors"):
            print("\nWarnings/Errors:", final_state.get("errors"))
            
    except Exception as e:
         print(f"❌ Execution failed: {e}")

if __name__ == "__main__":
    from dotenv import load_dotenv
    # Explicitly load from the outer layer since the user confirmed it's at D:\project\AI Agent\.env
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), '.env')
    load_dotenv(env_path)
    
    print("Medical AI Agent Flow Tester")
    print("Verifying API Keys...")
    gemini = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    deepseek = os.getenv("DEEPSEEK_API_KEY")
    
    print(f"Gemini/Google Key: {'Configured' if gemini else 'MISSING'}")
    print(f"DeepSeek Key: {'Configured' if deepseek else 'MISSING'}")
    
    if not gemini and not deepseek:
        print(f"\nSkipping tests. Please add API keys to {env_path} file first.")
        sys.exit(1)
        
    run_nutritionist_test()
    run_clinical_research_test()
