import asyncio
import os
import sys

# Add the project root to sys.path
sys.path.append(os.getcwd())

from medical_ai_agent.safety_utils import get_ddi_warnings
from medical_ai_agent.nodes.safety import ddi_checker_node
from medical_ai_agent.models import ClinicalAssessment, PrescriptionExtraction, Medicine

# --- CRITICAL WINDOWS ENCODING FIX ---
import sys
if sys.platform == "win32":
    import codecs
    sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, 'strict')
    sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, 'strict')

async def test_ddi_logic():
    print("\n--- Testing DDI Warning Logic (LLM) ---")
    # High risk pair
    drug_list = ["Aspirin", "Warfarin"]
    warnings = await get_ddi_warnings(drug_list)
    print(f"Drugs: {', '.join(drug_list)}")
    if warnings:
        for w in warnings:
            print(f"Found: {w}")
    else:
        print("No warnings found (Check if API is reachable).")

async def test_ddi_node():
    print("\n--- Testing DDI Graph Node ---")
    state = {
        "extracted_prescription": PrescriptionExtraction(
            medicines=[Medicine(name="Aspirin")]
        ),
        "patient_snapshot": {
            "recent_meds": [{"medicine_name": "Warfarin"}]
        },
        "clinical_assessment": ClinicalAssessment(
            risks_identified=[],
            assessment_summary="Testing assessment",
            triage_instructions="Proceed"
        )
    }
    
    # Run the node
    new_state = await ddi_checker_node(state)
    
    assessment = new_state.get("clinical_assessment")
    if assessment and assessment.risks_identified:
        print(f"✅ Node Success: Found {len(assessment.risks_identified)} risks in assessment.")
        for r in assessment.risks_identified:
            print(f"  Risk: {r}")
    else:
        print("❌ Node Failed to find risks or update assessment.")

async def main():
    await test_ddi_logic()
    await test_ddi_node()

if __name__ == "__main__":
    asyncio.run(main())
