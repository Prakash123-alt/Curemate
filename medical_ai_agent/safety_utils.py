import logging
from typing import List, Dict, Optional
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from langchain_core.messages import SystemMessage, HumanMessage
import json

logger = logging.getLogger(__name__)

async def get_ddi_warnings(drug_list: List[str]) -> List[str]:
    """
    Analyzes a list of drugs for potential interactions using a specialized LLM prompt.
    Replaces the defunct NLM interaction API.
    """
    if len(drug_list) < 2:
        return []
        
    print(f"--- CLINICAL SAFETY: LLM DDI ANALYSIS for {', '.join(drug_list)} ---")
    
    prompt = f"""
    You are an expert clinical pharmacologist.
    Analyze the following list of medications for any potential drug-drug interactions (DDIs).
    
    Drug List: {', '.join(drug_list)}
    
    TASKS:
    1. Identify any significant pharmacological interactions.
    2. For each interaction, provide:
       - The drugs involved.
       - The severity (High, Moderate, Low).
       - A brief clinical explanation of the interaction.
       
    FORMAT YOUR RESPONSE AS A JSON LIST of strings, where each string is a warning.
    Example: ["⚠️ *High Interaction*: Aspirin + Warfarin - Increased risk of severe bleeding.", "⚠️ *Moderate Interaction*: ..."]
    If NO significant interactions are found, return an empty list [].
    
    RETURN ONLY THE JSON LIST.
    """
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        messages = [
            SystemMessage(content="You are a strict pharmaceutical safety API. Output only valid JSON lists of strings."),
            HumanMessage(content=prompt)
        ]
        
        response = await llm.ainvoke(messages)
        content = str(response.content).strip()
        
        # Clean markdown if present
        if content.startswith("```json"):
            content = content.replace("```json", "").replace("```", "").strip()
        elif content.startswith("```"):
            content = content.replace("```", "").strip()
            
        warnings = json.loads(content)
        if isinstance(warnings, list):
            return warnings
        return []
        
    except Exception as e:
        logger.error(f"LLM DDI Check failed: {e}")
        return [f"⚠️ *Safety Warning*: Could not complete automated drug interaction check for: {', '.join(drug_list)}. Please consult a pharmacist."]
