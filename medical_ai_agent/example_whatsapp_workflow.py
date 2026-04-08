"""
Complete Example: Medical AI Agent with WhatsApp Notifications

This script demonstrates the full workflow from prescription image
to WhatsApp notification delivery.
"""

import asyncio
from datetime import datetime

from medical_ai_agent.graph import build_graph
from medical_ai_agent.models import (
    PrescriptionExtraction,
    Medicine,
    PatientContext,
    ClinicalAssessment
)


async def example_1_simple_prescription():
    """
    Example 1: Simple prescription with medication schedule notification.
    """
    print("\n" + "="*70)
    print("EXAMPLE 1: Simple Prescription Processing")
    print("="*70)
    
    # Build the graph
    graph = build_graph()
    
    # Prepare input state
    # In production, this would come from actual OCR and database
    input_state = {
        "image_path": "sample_prescription.jpg",
        "patient_id": "P12345",
        
        # Mock extracted prescription
        "extracted_prescription": PrescriptionExtraction(
            doctor_name="Dr. Sharma",
            date="2026-02-20",
            symptoms=["Cough", "Fever"],
            medicines=[
                Medicine(
                    name="Paracetamol",
                    strength="650mg",
                    frequency="1-1-1",
                    instructions="After meals"
                ),
                Medicine(
                    name="Azithromycin",
                    strength="500mg",
                    frequency="0-0-1",
                    instructions="After dinner for 5 days"
                )
            ]
        ),
        
        # Mock patient context with phone number
        "patient_context": PatientContext(
            patient_id="P12345",
            patient_name="Rahul Kumar",
            phone_number="+919876543210",  # REPLACE WITH YOUR TEST NUMBER
            preferred_language="en",
            chronic_conditions=[],
            allergies=[]
        ),
        
        "ocr_confidence": 0.95,
        "needs_human_review": False,
        "retrieved_guidelines": "Standard treatment protocol for respiratory infection.",
        "errors": []
    }
    
    print("\n📋 Processing prescription for:", input_state["patient_context"].patient_name)
    print(f"   Patient ID: {input_state['patient_id']}")
    print(f"   Medications: {len(input_state['extracted_prescription'].medicines)}")
    
    # Run the graph
    # Note: Since we're mocking, we skip OCR and verification nodes
    # In production, you'd start with just image_path and patient_id
    
    result = await graph.ainvoke(input_state)
    
    # Display results
    print("\n✅ Processing Complete!")
    print(f"\n📱 Notifications Sent: {len(result.get('notification_results', []))}")
    
    for notif in result.get("notification_results", []):
        status_emoji = "✓" if notif.status == "sent" else "✗"
        print(f"   {status_emoji} {notif.notification_type}: {notif.status}")
        if notif.message_sid:
            print(f"      SID: {notif.message_sid}")
        if notif.error:
            print(f"      Error: {notif.error}")
    
    return result


async def example_2_drug_interaction_warning():
    """
    Example 2: Prescription with drug interaction → Clinical warning notification.
    """
    print("\n" + "="*70)
    print("EXAMPLE 2: Drug Interaction Warning")
    print("="*70)
    
    graph = build_graph()
    
    input_state = {
        "image_path": "prescription_interaction.jpg",
        "patient_id": "P67890",
        
        "extracted_prescription": PrescriptionExtraction(
            doctor_name="Dr. Patel",
            date="2026-02-20",
            symptoms=["Pain", "Inflammation"],
            medicines=[
                Medicine(
                    name="Aspirin",
                    strength="75mg",
                    frequency="0-0-1",
                    instructions="After dinner"
                ),
                Medicine(
                    name="Ibuprofen",
                    strength="400mg",
                    frequency="1-0-1",
                    instructions="When needed for pain"
                )
            ]
        ),
        
        "patient_context": PatientContext(
            patient_id="P67890",
            patient_name="Priya Sharma",
            phone_number="+919876543210",  # REPLACE WITH YOUR TEST NUMBER
            preferred_language="hi",  # Hindi
            chronic_conditions=["Hypertension"],
            allergies=[]
        ),
        
        # Mock clinical assessment with risks
        "clinical_assessment": ClinicalAssessment(
            risks_identified=[
                "Drug interaction: Aspirin + Ibuprofen increases bleeding risk",
                "Monitor blood pressure closely with concurrent NSAID use"
            ],
            assessment_summary="Multiple NSAIDs prescribed together",
            triage_instructions="Consult doctor before taking both medicines together. Consider alternative pain relief.",
            red_flags=[],
            needs_human_review=True
        ),
        
        "ocr_confidence": 0.92,
        "needs_human_review": False,
        "retrieved_guidelines": "AIIMS guideline: Avoid concurrent use of multiple NSAIDs.",
        "errors": []
    }
    
    print("\n⚠️  Processing prescription with potential drug interaction")
    print(f"   Patient: {input_state['patient_context'].patient_name}")
    print(f"   Medicines: Aspirin + Ibuprofen")
    
    result = await graph.ainvoke(input_state)
    
    print("\n✅ Processing Complete!")
    print(f"\n📱 Notifications Sent: {len(result.get('notification_results', []))}")
    
    for notif in result.get("notification_results", []):
        status_emoji = "✓" if notif.status == "sent" else "✗"
        print(f"   {status_emoji} {notif.notification_type}: {notif.status}")
        if notif.notification_type == "clinical_warning":
            print(f"      ⚠️  Warning message sent to patient")
    
    return result


async def example_3_critical_alert():
    """
    Example 3: Severe contraindication → Critical alert notification.
    """
    print("\n" + "="*70)
    print("EXAMPLE 3: Critical Health Alert")
    print("="*70)
    
    graph = build_graph()
    
    input_state = {
        "image_path": "prescription_critical.jpg",
        "patient_id": "P11111",
        
        "extracted_prescription": PrescriptionExtraction(
            doctor_name="Dr. Kumar",
            date="2026-02-20",
            symptoms=["Nausea", "Dizziness"],
            medicines=[
                Medicine(
                    name="Digoxin",
                    strength="0.25mg",
                    frequency="0-0-1",
                    instructions="After dinner"
                )
            ]
        ),
        
        "patient_context": PatientContext(
            patient_id="P11111",
            patient_name="Amit Verma",
            phone_number="+919876543210",  # REPLACE WITH YOUR TEST NUMBER
            preferred_language="en",
            chronic_conditions=["Atrial Fibrillation", "Renal Insufficiency"],
            allergies=[]
        ),
        
        # Mock clinical assessment with RED FLAGS
        "clinical_assessment": ClinicalAssessment(
            risks_identified=[
                "Digoxin toxicity risk with renal insufficiency",
                "Symptoms (nausea, dizziness) suggest possible digoxin toxicity"
            ],
            assessment_summary="Critical: Possible digoxin toxicity in patient with renal insufficiency",
            triage_instructions="STOP medication immediately. Contact doctor urgently. Go to hospital if symptoms worsen.",
            red_flags=[
                "🆘 SUSPECTED DIGOXIN TOXICITY",
                "Patient has renal insufficiency - high toxicity risk",
                "Immediate medical attention required"
            ],
            needs_human_review=True
        ),
        
        "ocr_confidence": 0.88,
        "needs_human_review": True,
        "retrieved_guidelines": "AIIMS: Digoxin dosage must be adjusted for renal function. Monitor for toxicity.",
        "errors": []
    }
    
    print("\n🆘 Processing prescription with CRITICAL concerns")
    print(f"   Patient: {input_state['patient_context'].patient_name}")
    print(f"   Red Flags: {len(input_state['clinical_assessment'].red_flags)}")
    
    result = await graph.ainvoke(input_state)
    
    print("\n✅ Processing Complete!")
    print(f"\n📱 Notifications Sent: {len(result.get('notification_results', []))}")
    
    for notif in result.get("notification_results", []):
        status_emoji = "✓" if notif.status == "sent" else "✗"
        print(f"   {status_emoji} {notif.notification_type}: {notif.status}")
        if notif.notification_type == "critical_alert":
            print(f"      🆘 CRITICAL ALERT sent to patient")
            print(f"      ⚡ Immediate action required")
    
    return result


async def example_4_manual_notification():
    """
    Example 4: Send manual notification without full workflow.
    """
    print("\n" + "="*70)
    print("EXAMPLE 4: Manual Notification")
    print("="*70)
    
    from medical_ai_agent.nodes.notifier import send_immediate_notification
    
    print("\n📤 Sending custom notification...")
    
    result = await send_immediate_notification(
        patient_id="P99999",
        phone_number="+919876543210",  # REPLACE WITH YOUR TEST NUMBER
        message="""🏥 *CureMate Health Update*

Hello! This is a test notification from CureMate.

Your lab results are ready. Please log in to the app to view them.

- Team CureMate""",
        notification_type="lab_results"
    )
    
    print(f"\n✅ Notification Status: {result.status}")
    if result.message_sid:
        print(f"   Message SID: {result.message_sid}")
    if result.error:
        print(f"   Error: {result.error}")
    
    return result


async def main():
    """Run all examples."""
    print("\n" + "="*70)
    print("MEDICAL AI AGENT - WHATSAPP NOTIFICATIONS")
    print("Complete Workflow Examples")
    print("="*70)
    print(f"\nTimestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    print("\n⚠️  IMPORTANT:")
    print("   1. Update phone numbers in examples with YOUR test number")
    print("   2. Ensure Twilio credentials are set in environment")
    print("   3. Join Twilio sandbox if using sandbox number")
    print("   4. Set ENABLE_NOTIFICATIONS=true")
    
    input("\nPress Enter to start examples (or Ctrl+C to cancel)...")
    
    # Run examples
    examples = [
        ("Simple Prescription", example_1_simple_prescription),
        ("Drug Interaction Warning", example_2_drug_interaction_warning),
        ("Critical Alert", example_3_critical_alert),
        ("Manual Notification", example_4_manual_notification)
    ]
    
    for name, example_func in examples:
        try:
            await example_func()
            input(f"\n✓ {name} complete. Press Enter for next example...")
        except KeyboardInterrupt:
            print("\n\nExamples cancelled by user.")
            break
        except Exception as e:
            print(f"\n✗ Error in {name}: {e}")
            import traceback
            traceback.print_exc()
            input("\nPress Enter to continue...")
    
    print("\n" + "="*70)
    print("ALL EXAMPLES COMPLETE!")
    print("="*70)
    print("\n💡 Tips:")
    print("   - Check your WhatsApp for messages")
    print("   - Review Twilio console for delivery status")
    print("   - Adjust templates in notification_templates.py")
    print("   - Monitor notification_results in state")
    print("\n" + "="*70 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
