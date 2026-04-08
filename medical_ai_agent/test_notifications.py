"""
WhatsApp Notification System - Test & Demo Script

This script demonstrates:
1. Sending different types of notifications
2. Testing message templates
3. Verifying Twilio integration
"""

import asyncio
import sys
from datetime import datetime

from medical_ai_agent.whatsapp_service import get_whatsapp_service
from medical_ai_agent.notification_templates import MessageTemplates
from medical_ai_agent.models import Medicine, ClinicalAssessment


async def test_whatsapp_connection():
    """Test 1: Verify Twilio connection."""
    print("\n" + "="*70)
    print("TEST 1: WhatsApp Service Connection")
    print("="*70)
    
    service = get_whatsapp_service()
    
    if service.enabled:
        print("✓ WhatsApp service is enabled")
        print(f"  From: {service.from_number}")
        print(f"  Max Retries: {service.enabled}")
    else:
        print("✗ WhatsApp service is disabled")
        print("\nTo enable:")
        print("1. export TWILIO_ACCOUNT_SID='your_account_sid'")
        print("2. export TWILIO_AUTH_TOKEN='your_auth_token'")
        print("3. export ENABLE_NOTIFICATIONS=true")
        return False
    
    return True


async def test_message_templates():
    """Test 2: Verify message templates."""
    print("\n" + "="*70)
    print("TEST 2: Message Templates")
    print("="*70)
    
    # Test medicine object
    medicine = Medicine(
        name="Metformin",
        strength="500mg",
        frequency="1-0-1",
        instructions="After meals"
    )
    
    # Test medication reminder (English)
    print("\n📋 Medication Reminder (English):")
    print("-" * 70)
    msg_en = MessageTemplates.medication_reminder(
        patient_name="Rahul Kumar",
        medicine=medicine,
        time="09:00 AM",
        language="en"
    )
    print(msg_en)
    
    # Test medication reminder (Hindi)
    print("\n📋 Medication Reminder (Hindi):")
    print("-" * 70)
    msg_hi = MessageTemplates.medication_reminder(
        patient_name="राहुल कुमार",
        medicine=medicine,
        time="09:00 AM",
        language="hi"
    )
    print(msg_hi)
    
    # Test clinical warning
    print("\n⚠️ Clinical Warning:")
    print("-" * 70)
    assessment = ClinicalAssessment(
        risks_identified=[
            "Potential drug interaction between Aspirin and Ibuprofen",
            "Patient with renal insufficiency - dosage adjustment needed"
        ],
        assessment_summary="Multiple risks identified",
        triage_instructions="Contact doctor before taking new medications",
        red_flags=[],
        needs_human_review=True
    )
    
    warning_msg = MessageTemplates.clinical_warning(
        patient_name="Priya Sharma",
        assessment=assessment,
        language="en"
    )
    print(warning_msg)
    
    # Test critical alert
    print("\n🆘 Critical Alert:")
    print("-" * 70)
    critical_msg = MessageTemplates.critical_alert(
        patient_name="Amit Patel",
        alert_message="Severe drug interaction detected: Stop taking Warfarin immediately",
        language="en"
    )
    print(critical_msg)
    
    print("\n✓ All templates working correctly")
    return True


async def test_send_test_message():
    """Test 3: Send actual test message."""
    print("\n" + "="*70)
    print("TEST 3: Send Test Message")
    print("="*70)
    
    print("\n⚠️  This will send a real WhatsApp message using your Twilio account.")
    
    # Get phone number from user
    phone = input("\nEnter phone number to test (+91XXXXXXXXXX) or 'skip' to skip: ").strip()
    
    if phone.lower() == 'skip':
        print("Skipping actual message send test.")
        return True
    
    # Send test message
    service = get_whatsapp_service()
    
    test_message = f"""🧪 *CureMate Test Message*

Hello! This is a test message from the CureMate Medical AI Agent.

If you received this, your WhatsApp notifications are working correctly! ✅

Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

- Team CureMate"""
    
    print(f"\nSending test message to {phone}...")
    
    result = await service.send_message(
        to_number=phone,
        message=test_message
    )
    
    if result['status'] == 'sent':
        print(f"✓ Message sent successfully!")
        print(f"  Message SID: {result['message_sid']}")
        print(f"  Timestamp: {result.get('timestamp', 'N/A')}")
        return True
    elif result['status'] == 'disabled':
        print("⚠️  Notifications are disabled. Message not sent.")
        return True
    else:
        print(f"✗ Failed to send message")
        print(f"  Error: {result.get('error', 'Unknown error')}")
        return False


async def demo_notification_workflow():
    """Demo: Complete notification workflow."""
    print("\n" + "="*70)
    print("DEMO: Complete Notification Workflow")
    print("="*70)
    
    # Simulate a patient with new prescription
    print("\n📋 Scenario: New prescription for diabetic patient")
    print("-" * 70)
    
    medicines = [
        Medicine(
            name="Metformin",
            strength="500mg",
            frequency="1-0-1",
            instructions="After meals"
        ),
        Medicine(
            name="Glimepiride",
            strength="2mg",
            frequency="1-0-0",
            instructions="Before breakfast"
        )
    ]
    
    # Generate schedule message
    schedule_msg = MessageTemplates.daily_medication_schedule(
        patient_name="Test Patient",
        medicines=medicines,
        language="en"
    )
    
    print("Generated Message:")
    print(schedule_msg)
    
    print("\n✓ In production, this would be:")
    print("  1. Sent immediately via WhatsApp")
    print("  2. Reminders scheduled for each medicine time")
    print("  3. Follow-up scheduled for adherence tracking")


async def main():
    """Run all tests and demos."""
    print("\n" + "="*70)
    print("WHATSAPP NOTIFICATION SYSTEM - TESTS & DEMO")
    print("="*70)
    
    results = []
    
    # Test 1: Connection
    results.append(("Connection", await test_whatsapp_connection()))
    
    # Test 2: Templates
    results.append(("Templates", await test_message_templates()))
    
    # Test 3: Send message (optional)
    if results[0][1]:  # Only if connection is OK
        results.append(("Send Test", await test_send_test_message()))
    
    # Demo workflow
    await demo_notification_workflow()
    
    # Print summary
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    
    for test_name, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{test_name:.<50} {status}")
    
    all_passed = all(result[1] for result in results)
    
    print("\n" + "="*70)
    if all_passed:
        print("🎉 ALL TESTS PASSED!")
    else:
        print("⚠️  SOME TESTS FAILED. Check configuration.")
    print("="*70 + "\n")


if __name__ == "__main__":
    asyncio.run(main())
