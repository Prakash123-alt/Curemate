import logging
import base64
import os
from langchain_core.prompts import ChatPromptTemplate
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.models import NutritionSuggestion

logger = logging.getLogger(__name__)

async def food_vision_node(state: AgentState):
    """
    Phase 10: Nani Nutritionist (Vision Node)
    Analyzes food plate images strictly mapped to a Pydantic NutritionSuggestion object 
    to prevent hallucinations and provide culturally appropriate micro-corrections.
    """
    print("--- LAYER 10: NANI NUTRITIONIST (Gemini Vision) ---")
    
    food_image_path = state.get("food_image_path")
    patient_context = state.get("patient_context")
    persona_type = state.get("persona_type", "Coach")
    
    if not food_image_path or not os.path.exists(food_image_path):
        return {"nutrition_suggestion": None}

    # Base64 encode the image
    with open(food_image_path, "rb") as image_file:
        image_data = base64.b64encode(image_file.read()).decode("utf-8")
        
    file_extension = food_image_path.split(".")[-1].lower()
    mime_type = "image/jpeg"
    if file_extension == "png": mime_type = "image/png"
    elif file_extension == "webp": mime_type = "image/webp"

    # Fetch conditions for strict constraint mapping
    conditions = patient_context.chronic_conditions if patient_context else []
    conditions_str = ", ".join(conditions) if conditions else "None"

    # Dynamic Prompt Construction tied strictly to Pydantic
    system_prompt = f"""You are 'Nani Nutritionist', a caring, knowledgeable elder Indian health companion. 
    You are analyzing an image of a food plate uploaded by a user on WhatsApp.
    
    USER CONTEXT:
    - Chronic Conditions: {conditions_str}
    - Demographic Persona: {persona_type} (Coach is under 50, Companion is over 50).
    
    YOUR TASK:
    1. Identify the primary foods in the image (especially high-carb or sugary Indian dishes like rice, chole bhature, sweets).
    2. Provide a brief, completely non-judgmental analysis of how it affects their specific chronic conditions.
    3. Suggest a polite Indian diet alternative for their NEXT meal to balance it out.
    4. Provide a tiny, frictionless physical micro-task they can do RIGHT NOW based on their persona. (e.g. if 'Coach', suggest 5 mins desk stretches; if 'Companion', suggest a 10 min indoor walk).
    
    CRITICAL SAFETY RULES:
    - Do NOT scold the user.
    - Do NOT generate full meal plans. 
    - You must strictly output JSON matching the provided schema exactly. Do not hallucinate fields.
    """
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", [
            {"type": "text", "text": "Please analyze my meal and give me my next steps safely."},
            {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_data}"}}
        ])
    ])
    
    llm = get_gemini_llm()
    structured_llm = llm.with_structured_output(NutritionSuggestion)
    
    print("Model is analyzing food plate and generating strict Micro-Corrections...")
    try:
        chain = prompt | structured_llm
        result = await invoke_with_retry(chain, {"image_path": food_image_path})
        
        # Format the result nicely for the state
        suggestion_text = (
            f"Dietary Analysis: {result.dietary_analysis}\n\n"
            f"Next Meal Suggestion: {result.polite_alternative}\n\n"
            f"Actionable Micro-Task: {result.physical_micro_task}"
        )
        print(f"✅ Extracted Nutrition Micro-Correction:\n{suggestion_text}")
        
        return {"nutrition_suggestion": result}
        
    except Exception as e:
        logger.error(f"Error in food vision node: {e}")
        return {
            "nutrition_suggestion": None,
            "errors": [f"Nani Nutritionist Error: {str(e)}"]
        }
