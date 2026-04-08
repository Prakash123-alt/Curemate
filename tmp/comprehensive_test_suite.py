import asyncio
import os
import sys
import json
import time
from uuid import uuid4

# Add project root to sys.path
sys.path.append(os.getcwd())

from medical_ai_agent.api import process_patient_request, agent_graph
from medical_ai_agent.database import init_db_pool, close_db_pool
from medical_ai_agent.models import Medicine, PrescriptionExtraction

# --- Encoding Fix Removed ---
import sys
# Standard prints will be used.

async def run_scenario(name, sender, body, media_url=None, content_type=None):
    print(f"\n{'='*60}")
    print(f"RUNNING SCENARIO: {name}")
    print(f"Input: {body}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    try:
        # Get the initial state (processed by Babel Fish translating to English)
        result = await process_patient_request(
            sender=sender, 
            body=body, 
            media_url=media_url, 
            content_type=content_type,
            return_state_only=True
        )
        
        if isinstance(result, str):
            duration = time.time() - start_time
            print(f"\n[Duration]: {duration:.2f}s")
            print(f"[Onboarding/Direct Response]:\n{result}")
            return result

        # result is the initial_state dict. Now we RUN THE GRAPH.
        print(f"--- Executing Graph for Scenario: {name} ---")
        
        # Configure LangSmith thread
        config = {"configurable": {"thread_id": result.get("session_id", "test_suite")}}
        
        final_state = await agent_graph.ainvoke(result, config=config)
        
        duration = time.time() - start_time
        print(f"\n[Total Duration]: {duration:.2f}s")
        
        # Print results from final_state
        print(f"[Triage Level]: {final_state.get('triage_level')}")
        print(f"[Triage Reason]: {final_state.get('triage_reason')}")
        print(f"[Language]: {final_state.get('user_language_code')}")
        
        if final_state.get("final_message"):
            print(f"\n[Final Message]:\n{final_state.get('final_message')}")
        
        if final_state.get("clinical_assessment"):
            assessment = final_state.get("clinical_assessment")
            print(f"\n[Clinical Assessment]:")
            print(f"  - Summary: {assessment.assessment_summary}")
            print(f"  - Risks: {assessment.risks_identified}")
            print(f"  - Escalation Required: {getattr(assessment, 'is_escalation_required', False)}")
            
        return final_state

    except Exception as e:
        print(f"Error in Scenario {name}: {e}")
        import traceback
        traceback.print_exc()
        return None

async def seed_fully_onboarded_user(phone):
    from medical_ai_agent.database import get_db_connection
    from medical_ai_agent.api import normalize_phone
    phone = normalize_phone(phone)
    user_id = str(uuid4())
    async with get_db_connection() as conn:
        # Delete if exists
        await conn.execute("DELETE FROM users WHERE whatsapp_number = $1", phone)
        # Insert fully onboarded user
        await conn.execute(
            """INSERT INTO users (user_id, whatsapp_number, first_name, age, gender, persona_type, onboarding_step) 
               VALUES ($1, $2, 'Yasin', 65, 'Male', 'Companion', 6)""",
            user_id, phone
        )
        # Add a baseline medication to test DDI
        await conn.execute(
            """INSERT INTO prescriptions (prescription_id, user_id, extracted_json, is_verified) 
               VALUES ($1, $2, $3, TRUE)""",
            str(uuid4()), user_id, json.dumps({"medicines": [{"name": "Warfarin", "dosage": "5mg daily"}]})
        )
    print(f"Seeded fully onboarded user: {phone} with Warfarin in profile.")
    return user_id

async def main():
    await init_db_pool()
    
    # Mock Sender
    test_phone = "+919999999999"
    await seed_fully_onboarded_user(test_phone)
    
    # SCENARIO 1: High-Risk Hindi Clinical Query (Chest Pain)
    await run_scenario(
        "Scenario 1: Hindi Emergency (Chest Pain)",
        sender=test_phone,
        body="Nani, mere seene mein bahut tez dard ho raha hai aur saas lene mein takleef hai. Main kya karu?"
    )
    
    # SCENARIO 2: Complex DDI (Clopidogrel vs Warfarin)
    await run_scenario(
        "Scenario 2: DDI Interaction Check",
        sender=test_phone,
        body="Nanny, Doctor has prescribed me Clopidogrel today. Since I already take Warfarin daily, is this combination safe for me?"
    )

    # SCENARIO 3: Nutrition (Diabetes + Sugar)
    await run_scenario(
        "Scenario 3: Lifestyle & Nutrition",
        sender=test_phone,
        body="I am feeling a bit tired. Can I have a glass of chilled fruit juice? Remember I have high blood sugar."
    )
    
    # SCENARIO 4: Emotional Support / Engagement
    await run_scenario(
        "Scenario 4: Emotional Support",
        sender=test_phone,
        body="I feel very lonely today. My son hasn't called in weeks. I don't feel like taking my medicines either."
    )

    await close_db_pool()

if __name__ == "__main__":
    asyncio.run(main())
