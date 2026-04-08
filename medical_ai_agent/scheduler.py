"""
Proactive Medication & Health Monitoring Scheduler.

Runs as a background thread inside the FastAPI server.
- Every 15 min: checks medication_schedules for upcoming doses → sends WhatsApp reminders
- Every 6 hours: monitors patient health conditions → sends smart alerts

Uses APScheduler (BackgroundScheduler).
"""
import logging
import json
import os
import asyncio
from medical_ai_agent.database import get_db_connection
from datetime import datetime, timedelta
from langchain_core.messages import SystemMessage, HumanMessage
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

PG_URI = config.PG_URI

REMINDER_SYSTEM_PROMPT = """You are 'Sister Nani', a caring elder Indian health companion on WhatsApp.
Generate a warm, personalized medication reminder in 2-3 short sentences.

RULES:
- Use the patient's first name
- Mention the medicine name and dosage
- If streak > 7 days, praise their consistency
- If streak was broken (0 days), gently encourage restart
- Add a relevant health tip based on their conditions
- Keep it under 3 sentences, no markdown formatting
- Use natural Hindi-English mix if the name sounds Indian
- Add one relevant emoji"""


async def check_medication_reminders():
    """
    Cron job: Check for upcoming medication doses and send WhatsApp reminders.
    Runs every 15 minutes.
    """
    print(f"\n[Cron] Medication Reminder Check - {datetime.now().strftime('%H:%M')}")
    
    try:
        async with get_db_connection() as conn:
            # Find all patients with medication due in the next 15 minutes
            due_meds = await conn.fetch("""
                SELECT 
                    u.whatsapp_number, u.first_name, u.age,
                    mm.brand_name, ms.dosage, ms.anchor_event, 
                    ms.calculated_time, ms.current_streak,
                    mp.chronic_conditions
                FROM medication_schedules ms
                JOIN users u ON ms.user_id = u.user_id
                JOIN medicines_master mm ON ms.medicine_id = mm.medicine_id
                LEFT JOIN medical_profiles mp ON u.user_id = mp.user_id
                WHERE ms.calculated_time::time BETWEEN LOCALTIME AND (LOCALTIME + INTERVAL '15 minutes')::time
            """)
        
        if not due_meds:
            print("  No medications due in the next 15 minutes.")
            return
        
        print(f"  [Meds] Found {len(due_meds)} medication(s) due!")
        
        for row in due_meds:
            whatsapp, first_name, age, med_name, dosage, anchor, time_due, streak, conditions = row['whatsapp_number'], row['first_name'], row['age'], row['brand_name'], row['dosage'], row['anchor_event'], row['calculated_time'], row['current_streak'], row['chronic_conditions']
            await _send_medication_reminder(
                whatsapp_number=whatsapp,
                first_name=first_name,
                age=age,
                medicine_name=med_name,
                dosage=dosage,
                anchor_event=anchor,
                time_due=str(time_due),
                streak=streak or 0,
                conditions=conditions
            )
            
    except Exception as e:
        logger.error(f"[Cron] Medication check error: {e}")


async def _send_medication_reminder(whatsapp_number, first_name, age, medicine_name, dosage, 
                               anchor_event, time_due, streak, conditions):
    """Generate a personalized reminder via Gemini Flash and send via Twilio."""
    
    # Generate personalized message using Gemini Flash
    try:
        from medical_ai_agent.llm_utils import get_gemini_llm
        
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.7)
        
        context = (
            f"Patient: {first_name}, Age: {age}\n"
            f"Medicine: {medicine_name} ({dosage})\n"
            f"Timing: {anchor_event} at {time_due}\n"
            f"Current streak: {streak} days\n"
            f"Conditions: {json.dumps(conditions) if conditions else 'None'}"
        )
        
        response = await llm.ainvoke([
            SystemMessage(content=REMINDER_SYSTEM_PROMPT),
            HumanMessage(content=f"Generate a medication reminder:\n{context}")
        ])
        
        content = response.content
        if isinstance(content, list):
            content = " ".join([str(c.get("text", "")) for c in content if isinstance(c, dict)])
        message = str(content).strip()
        
    except Exception as e:
        logger.error(f"Gemini reminder generation failed: {e}")
        # Fallback to template message
        message = f"💊 {first_name}, time for your {medicine_name} ({dosage})! Don't miss today's dose."
    
    # Send via Twilio
    await _send_whatsapp_message(whatsapp_number, message)
    print(f"  [OK] Reminder sent to {first_name} ({whatsapp_number}): {medicine_name}")


async def check_health_conditions():
    """
    Cron job: Monitor patient health conditions and send smart alerts.
    Runs every 6 hours.
    """
    print(f"\n[Cron] Health Condition Monitor - {datetime.now().strftime('%H:%M')}")
    
    try:
        async with get_db_connection() as conn:
            # Find patients with broken streaks (missed meds for > 24 hours)
            at_risk = await conn.fetch("""
                SELECT 
                    u.whatsapp_number, u.first_name, u.engagement_score,
                    mm.brand_name, ms.current_streak
                FROM medication_schedules ms
                JOIN users u ON ms.user_id = u.user_id
                JOIN medicines_master mm ON ms.medicine_id = mm.medicine_id
                WHERE ms.current_streak = 0 
                AND u.engagement_score < 40
            """)
        
        if not at_risk:
            print("  No at-risk patients found.")
            return
        
        print(f"  [Alert] Found {len(at_risk)} at-risk patient(s) with broken streaks!")
        
        for row in at_risk:
            whatsapp, first_name, engagement, med_name, streak = row['whatsapp_number'], row['first_name'], row['engagement_score'], row['brand_name'], row['current_streak']
            message = (
                f"🤗 {first_name}, Nani ne notice kiya ki {med_name} miss ho gaya. "
                f"Koi baat nahi beta, aaj se phir shuru karte hain! "
                f"Ek baar yaad aaye toh le lena. 💪"
            )
            await _send_whatsapp_message(whatsapp, message)
            print(f"  [OK] Health alert sent to {first_name}: {med_name} streak broken")
            
    except Exception as e:
        logger.error(f"[Cron] Health monitor error: {e}")


async def _send_whatsapp_message(to_number: str, message: str):
    """Send a WhatsApp message via Twilio."""
    try:
        from twilio.rest import Client
        
        account_sid = config.TWILIO_ACCOUNT_SID
        auth_token = config.TWILIO_AUTH_TOKEN
        from_number = config.TWILIO_PHONE_NUMBER
        
        if not account_sid or not auth_token:
            logger.warning("Twilio credentials not set. Skipping WhatsApp send.")
            print(f"  [DRY RUN] Would send to {to_number}: {message[:80]}...")
            return
        
        client = Client(account_sid, auth_token)
        await asyncio.to_thread(
            client.messages.create,
            from_=f"whatsapp:{from_number}",
            to=f"whatsapp:{to_number}",
            body=message
        )
    except Exception as e:
        logger.error(f"Twilio send error to {to_number}: {e}")


def start_scheduler():
    """
    Start the background scheduler. Call this from FastAPI startup.
    Returns the scheduler instance for cleanup.
    """
    try:
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
    except ImportError:
        logger.warning("APScheduler not installed. Run: pip install apscheduler")
        print("APScheduler not installed. Proactive reminders disabled.")
        return None
    
    scheduler = AsyncIOScheduler()
    
    # Medication reminders: every 15 minutes
    scheduler.add_job(
        check_medication_reminders, 
        'interval', 
        minutes=15,
        id='medication_reminders',
        name='Medication Reminder Check'
    )
    
    # Health monitoring: every 6 hours
    scheduler.add_job(
        check_health_conditions, 
        'interval', 
        hours=6,
        id='health_monitor',
        name='Health Condition Monitor'
    )
    
    scheduler.start()
    print("Proactive Scheduler started:")
    print("   Medication reminders - every 15 min")
    print("   Health monitoring - every 6 hours")
    
    return scheduler
