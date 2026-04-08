import uvicorn
import os
import sys

# Add parent directory to path to allow imports from hierarchical_agent
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    print("--- Sister Nani Research Agent: Frontend Test Server ---")
    print("1. Serving index.html on http://localhost:8001")
    print("2. Parallel Research Agent (DeepSeek-R1) connected to WebSocket")
    print("3. No changes made to medical_ai_agent/ codebase.\n")
    
    uvicorn.run("hierarchical_agent.test_api:app", host="0.0.0.0", port=8001, reload=True)
