from medical_ai_agent.graph import build_graph
from dotenv import load_dotenv

import sys

def run(image_path: str, patient_id: str):
    load_dotenv()
    print("Initializing Medical AI Agent (LangGraph Architecture)...\n")
    
    # Build the LangGraph Application
    app = build_graph()
    
    food_image_path = None
    presc_image_path = None
    if "food" in image_path.lower():
        food_image_path = image_path
    else:
        presc_image_path = image_path
        
    # Initial input state
    initial_state = {
        "image_path": presc_image_path,
        "food_image_path": food_image_path,
        "patient_id": patient_id, 
        "session_id": f"test_{patient_id}",
        "chat_history": [],
        "persona_type": "Coach",
        "engagement_score": 60,
        "research_iteration_count": 0,
        "user_sentiment": "neutral",
        "weather_context": "Normal",
        "errors": []
    }
    
    try:
        # Execute Graph
        print("Starting execution stream...\n")
        # In this structural code, we use .invoke to run it fully for MVP purposes
        final_state = app.invoke(initial_state)
        
        print("\n\n" + "="*50)
        print("EXECUTION COMPLETE")
        print("="*50)
        
        print("\n[FINAL GENERATED MESSAGE TO PATIENT]")
        try:
            if "final_message" in final_state:
                print(f"\nFinal Message Length: {len(final_state['final_message'])}")
                print("-" * 50)
                print(final_state.get("final_message"))
                print("-" * 50)
            elif "errors" in final_state:
                print(f"\nGraph Execution Errors: {final_state['errors']}")
        except Exception as e:
            print(f"Error processing final state: {e}")
        
    except Exception as e:
        print(f"\nGraph Execution Failed: {str(e)}")

if __name__ == "__main__": # Run from terminal with: python medical_ai_agent/main.py <path_to_image> <patient_id>
    if len(sys.argv) < 3:
        print("Usage: python main.py <image_path> <patient_id>")
        sys.exit(1)
    run(sys.argv[1], sys.argv[2])
