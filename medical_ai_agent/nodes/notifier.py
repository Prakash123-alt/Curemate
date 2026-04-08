"""
Notification Node

Handles sending WhatsApp notifications to patients based on clinical assessments,
medication schedules, and warnings.

NOW WITH SMART SCHEDULING:
- Generates detailed medication schedules with optimal timing
- Accounts for meal times, drug interactions, and patient routine
"""

import logging
import asyncio
from typing import List
from datetime import datetime

from medical_ai_agent.state import AgentState
from medical_ai_agent.models import (
    NotificationPayload,
    NotificationResult,
    Medicine,
    ClinicalAssessment
)
from medical_ai_agent.whatsapp_service import get_whatsapp_service
from medical_ai_agent.notification_templates import MessageTemplates
from medical_ai_agent.medication_scheduler import get_schedule_generator

logger = logging.getLogger(__name__)


async def notification_node(state: AgentState) -> dict:
    """
    Layer 4: Notification Node
    
    Sends WhatsApp notifications to patients based on:
    - Clinical warnings and red flags
    - Medication reminders
    - Critical alerts
    
    Args:
        state: Current agent state with assessment and patient context
    
    Returns:
        Updated state with notification results
    """
    print("--- LAYER 4: WHATSAPP NOTIFICATION ---")
    
    patient_context = state.get("patient_context")
    clinical_assessment = state.get("clinical_assessment")
    prescription = state.get("extracted_prescription")
    
    # Check if patient has phone number
    if not patient_context or not patient_context.phone_number:
        logger.warning(f"No phone number for patient {state.get('patient_id')}. Skipping notifications.")
        return {
            "notifications_to_send": [],
            "notification_results": []
        }
    
    # Get WhatsApp service
    whatsapp = get_whatsapp_service()
    
    # Prepare notifications to send
    notifications: List[NotificationPayload] = []
    results: List[NotificationResult] = []
    
    # 1. Check for critical alerts (red flags)
    if clinical_assessment and clinical_assessment.red_flags:
        logger.info("Critical red flags detected. Sending emergency alert.")
        
        critical_message = MessageTemplates.critical_alert(
            patient_name=patient_context.patient_name or "Patient",
            alert_message="\n".join(clinical_assessment.red_flags),
            language=patient_context.preferred_language
        )
        
        notifications.append(NotificationPayload(
            patient_id=patient_context.patient_id,
            phone_number=patient_context.phone_number,
            message=critical_message,
            notification_type="critical_alert",
            language=patient_context.preferred_language,
            metadata={"red_flags": clinical_assessment.red_flags}
        ))
    
    # 2. Check for clinical warnings (non-critical risks)
    elif clinical_assessment and clinical_assessment.risks_identified:
        logger.info("Clinical risks identified. Sending warning notification.")
        
        warning_message = MessageTemplates.clinical_warning(
            patient_name=patient_context.patient_name or "Patient",
            assessment=clinical_assessment,
            language=patient_context.preferred_language
        )
        
        notifications.append(NotificationPayload(
            patient_id=patient_context.patient_id,
            phone_number=patient_context.phone_number,
            message=warning_message,
            notification_type="clinical_warning",
            language=patient_context.preferred_language,
            metadata={"risks": clinical_assessment.risks_identified}
        ))
    
    # 3. Send medication schedule for newly prescribed medicines
    if prescription and prescription.medicines:
        logger.info(f"Sending medication schedule for {len(prescription.medicines)} medicines.")
        
        # Generate detailed schedule using the scheduler
        scheduler = get_schedule_generator()
        today = datetime.now().strftime("%Y-%m-%d")
        
        try:
            schedules = scheduler.generate_schedule(
                medicines=prescription.medicines,
                patient_context=patient_context,
                start_date=today,
                interactions=clinical_assessment.drug_interactions if clinical_assessment else []
            )
            
            # Generate daily summary
            daily_summary = scheduler.generate_daily_summary(schedules, date=today)
            
            # Use template with the generated schedule
            schedule_message = f"{MessageTemplates.daily_medication_schedule(patient_context.patient_name or 'Patient', prescription.medicines, patient_context.preferred_language)}\n\n📅 DETAILED SCHEDULE:\n{daily_summary}"
            
            logger.info(f"✓ Generated detailed schedule for {len(schedules)} medicines")
            
        except Exception as e:
            logger.error(f"Failed to generate detailed schedule: {e}. Falling back to simple schedule.")
            schedule_message = MessageTemplates.daily_medication_schedule(
                patient_name=patient_context.patient_name or "Patient",
                medicines=prescription.medicines,
                language=patient_context.preferred_language
            )
        
        notifications.append(NotificationPayload(
            patient_id=patient_context.patient_id,
            phone_number=patient_context.phone_number,
            message=schedule_message,
            notification_type="medication_schedule",
            language=patient_context.preferred_language,
            metadata={
                "medicines": [med.name for med in prescription.medicines],
                "count": len(prescription.medicines),
                "has_detailed_schedule": 'schedules' in locals()
            }
        ))
    
    # Send all notifications
    if notifications:
        logger.info(f"Sending {len(notifications)} notifications to patient {patient_context.patient_id}")
        
        for notification in notifications:
            result = await whatsapp.send_message(
                to_number=notification.phone_number,
                message=notification.message
            )
            
            # Create notification result
            notification_result = NotificationResult(
                status=result.get("status", "failed"),
                message_sid=result.get("message_sid"),
                error=result.get("error"),
                notification_type=notification.notification_type,
                patient_id=notification.patient_id
            )
            
            results.append(notification_result)
            
            # Log result
            if notification_result.status == "sent":
                logger.info(f"✓ {notification.notification_type} sent successfully. SID: {notification_result.message_sid}")
            elif notification_result.status == "disabled":
                logger.warning(f"WhatsApp notifications are disabled. {notification.notification_type} not sent.")
            else:
                logger.error(f"✗ Failed to send {notification.notification_type}: {notification_result.error}")
            
            # Small delay between messages to avoid rate limiting
            if len(notifications) > 1:
                await asyncio.sleep(0.5)
    else:
        logger.info("No notifications to send.")
    
    print(f"Notifications sent: {len(results)}")
    
    return {
        "notifications_to_send": notifications,
        "notification_results": results
    }


async def schedule_medication_reminders(
    patient_id: str,
    phone_number: str,
    medicines: List[Medicine],
    patient_name: str = "Patient",
    language: str = "en"
) -> dict:
    """
    Schedule future medication reminders.
    
    This function would typically integrate with a task scheduler (Celery, Cloud Tasks, etc.)
    to send reminders at specific times.
    
    Args:
        patient_id: Patient identifier
        phone_number: Patient's WhatsApp number
        medicines: List of medicines to set reminders for
        patient_name: Patient's name
        language: Preferred language
    
    Returns:
        Dict with scheduled reminder details
    """
    logger.info(f"Scheduling medication reminders for patient {patient_id}")
    
    # In a production system, this would:
    # 1. Parse medicine frequency (1-0-1 = morning & night)
    # 2. Schedule tasks using Cloud Tasks, Celery, or cron jobs
    # 3. Store schedule in database
    # 4. Return confirmation
    
    # For now, just log the intent
    scheduled_reminders = []
    
    for medicine in medicines:
        # Parse frequency (e.g., "1-0-1" = morning and night)
        times = parse_medicine_frequency(medicine.frequency or "1-0-1")
        
        for time in times:
            scheduled_reminders.append({
                "medicine": medicine.name,
                "time": time,
                "patient_id": patient_id,
                "phone_number": phone_number
            })
            
            logger.info(f"  Scheduled: {medicine.name} at {time}")
    
    return {
        "status": "scheduled",
        "reminder_count": len(scheduled_reminders),
        "reminders": scheduled_reminders
    }


def parse_medicine_frequency(frequency: str) -> List[str]:
    """
    Parse medicine frequency notation into reminder times.
    
    Common notations:
    - "1-0-1": Morning and night (09:00, 21:00)
    - "1-1-1": Three times (09:00, 14:00, 21:00)
    - "0-0-1": Night only (21:00)
    - "twice daily": Morning and evening (09:00, 21:00)
    - "once daily": Morning (09:00)
    
    Args:
        frequency: Frequency string
    
    Returns:
        List of times in HH:MM format
    """
    frequency = frequency.lower().strip()
    
    # Parse numeric notation (e.g., "1-0-1")
    if "-" in frequency:
        parts = frequency.split("-")
        if len(parts) == 3:
            times = []
            if parts[0] != "0":  # Morning
                times.append("09:00")
            if parts[1] != "0":  # Afternoon
                times.append("14:00")
            if parts[2] != "0":  # Night
                times.append("21:00")
            return times if times else ["09:00"]
    
    # Parse text descriptions
    if "three times" in frequency or "thrice" in frequency:
        return ["09:00", "14:00", "21:00"]
    elif "twice" in frequency or "two times" in frequency:
        return ["09:00", "21:00"]
    elif "once" in frequency:
        return ["09:00"]
    elif "night" in frequency or "bedtime" in frequency:
        return ["21:00"]
    elif "morning" in frequency:
        return ["09:00"]
    
    # Default: once daily in the morning
    return ["09:00"]


async def send_immediate_notification(
    patient_id: str,
    phone_number: str,
    message: str,
    notification_type: str = "custom"
) -> NotificationResult:
    """
    Send an immediate notification (utility function).
    
    Args:
        patient_id: Patient identifier
        phone_number: Patient's WhatsApp number
        message: Message to send
        notification_type: Type of notification
    
    Returns:
        NotificationResult with send status
    """
    whatsapp = get_whatsapp_service()
    
    result = await whatsapp.send_message(
        to_number=phone_number,
        message=message
    )
    
    return NotificationResult(
        status=result.get("status", "failed"),
        message_sid=result.get("message_sid"),
        error=result.get("error"),
        notification_type=notification_type,
        patient_id=patient_id
    )
