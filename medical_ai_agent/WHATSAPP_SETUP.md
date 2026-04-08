# WhatsApp Notification System Setup Guide

## Overview

The WhatsApp notification system sends real-time alerts to patients via WhatsApp for:
- 💊 Medication reminders
- ⚠️ Clinical warnings and drug interactions
- 🆘 Critical health alerts
- 📅 Daily medication schedules
- 📊 Adherence reports

## Architecture

```
Clinical Assessment → Notification Node → WhatsApp Service (Twilio)
                                              ↓
                                       Patient's Phone
```

## Prerequisites

### 1. Twilio Account Setup

1. **Create Twilio Account**
   - Go to [twilio.com/try-twilio](https://www.twilio.com/try-twilio)
   - Sign up for a free account (includes trial credits)

2. **Get WhatsApp Sandbox Number**
   - Navigate to Messaging → Try it out → Send a WhatsApp message
   - Note your sandbox number (e.g., `whatsapp:+14155238886`)
   - Follow instructions to connect your test phone

3. **Get API Credentials**
   - Go to Console → Account Info
   - Copy your Account SID
   - Copy your Auth Token

4. **For Production** (Optional)
   - Apply for WhatsApp Business API approval
   - Get a dedicated WhatsApp Business number
   - Set up message templates (for compliance)

### 2. Environment Setup

```bash
# Install dependencies
pip install -r requirements_notifications.txt

# Set environment variables
export TWILIO_ACCOUNT_SID="ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
export TWILIO_AUTH_TOKEN="your_auth_token_here"
export TWILIO_WHATSAPP_NUMBER="whatsapp:+14155238886"
export ENABLE_NOTIFICATIONS=true
```

**For Windows (PowerShell):**
```powershell
$env:TWILIO_ACCOUNT_SID="ACxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx"
$env:TWILIO_AUTH_TOKEN="your_auth_token_here"
$env:TWILIO_WHATSAPP_NUMBER="whatsapp:+14155238886"
$env:ENABLE_NOTIFICATIONS="true"
```

### 3. WhatsApp Sandbox Activation

To receive messages in sandbox mode:

1. Send a message to Twilio's sandbox number: `+1 415 523 8886`
2. Message content: `join <your-sandbox-code>` (e.g., `join happy-tree`)
3. Wait for confirmation message
4. Your number is now registered!

## Configuration

### Basic Configuration ([config.py](config.py))

```python
# WhatsApp Notification Configuration
TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
TWILIO_WHATSAPP_NUMBER = os.getenv("TWILIO_WHATSAPP_NUMBER", "whatsapp:+14155238886")

ENABLE_NOTIFICATIONS = True
NOTIFICATION_LANGUAGE = "en"  # or "hi" for Hindi
MAX_RETRIES = 3
RETRY_DELAY = 5  # seconds
```

### Patient Context Requirements

For notifications to work, patient records must include:

```python
patient_context = PatientContext(
    patient_id="P12345",
    patient_name="Rahul Kumar",  # Required for personalized messages
    phone_number="+919876543210",  # Required for WhatsApp
    preferred_language="en",  # "en" or "hi"
    chronic_conditions=["Diabetes", "Hypertension"],
    allergies=["Penicillin"]
)
```

## Usage

### 1. Integration in Medical AI Agent

The notification system is automatically integrated into the graph:

```python
from medical_ai_agent.graph import build_graph

# Build and run the graph
graph = build_graph()

result = await graph.ainvoke({
    "image_path": "prescription.jpg",
    "patient_id": "P12345",
    # Notifications are sent automatically based on assessment
})

# Check notification results
for notif in result.get("notification_results", []):
    print(f"{notif.notification_type}: {notif.status}")
```

### 2. Manual Notification Sending

```python
from medical_ai_agent.nodes.notifier import send_immediate_notification

# Send a custom notification
result = await send_immediate_notification(
    patient_id="P12345",
    phone_number="+919876543210",
    message="Your lab results are ready. Please visit the portal.",
    notification_type="lab_results"
)

print(f"Status: {result.status}")
```

### 3. Medication Reminders

```python
from medical_ai_agent.nodes.notifier import schedule_medication_reminders
from medical_ai_agent.models import Medicine

medicines = [
    Medicine(
        name="Metformin",
        strength="500mg",
        frequency="1-0-1",
        instructions="After meals"
    )
]

# Schedule reminders
schedule = await schedule_medication_reminders(
    patient_id="P12345",
    phone_number="+919876543210",
    medicines=medicines,
    patient_name="Rahul Kumar",
    language="en"
)
```

## Message Types

### 1. Medication Reminder
Sent at scheduled times for each medicine.

**Triggers:**
- Scheduled time matches medicine frequency
- Patient enrolled in reminder program

**Example:** "🔔 It's time to take your Metformin 500mg..."

### 2. Clinical Warning
Sent when non-critical risks are identified.

**Triggers:**
- Drug interactions detected
- Dosage concerns for patient conditions
- Allergy warnings

**Example:** "⚠️ Drug interaction detected between Aspirin and Ibuprofen..."

### 3. Critical Alert
Sent immediately for emergency situations.

**Triggers:**
- Red flags in clinical assessment
- Severe contraindications
- Life-threatening interactions

**Example:** "🆘 CRITICAL ALERT: Stop taking Warfarin immediately..."

### 4. Medication Schedule
Sent after new prescription is verified.

**Triggers:**
- New prescription processed
- Medicines verified by clinical brain

**Example:** "📅 Today's Medication Schedule: 1. Metformin..."

### 5. Refill Reminder
Sent when medication supply is low.

**Triggers:**
- Medicine count reaches threshold (3-5 days remaining)

**Example:** "💊 Your Metformin has only 3 days remaining..."

### 6. Adherence Report
Weekly summary of medication compliance.

**Triggers:**
- Weekly schedule (every Sunday)

**Example:** "🌟 Your medication adherence last week: 95%..."

## Testing

### 1. Run Test Suite

```bash
python test_notifications.py
```

This will:
1. ✅ Verify Twilio connection
2. ✅ Test message templates
3. ✅ Send a test message (optional)
4. ✅ Demo complete workflow

### 2. Test Single Message

```python
from medical_ai_agent.whatsapp_service import get_whatsapp_service

service = get_whatsapp_service()

result = await service.send_message(
    to_number="+919876543210",
    message="Test message from CureMate"
)

print(result)
```

### 3. Check Message Status

```python
# Get delivery status
status = await service.get_message_status(message_sid)
print(f"Delivery status: {status['status']}")
```

## Multi-Language Support

### English Messages
```python
MessageTemplates.medication_reminder(
    patient_name="John Doe",
    medicine=medicine,
    time="09:00 AM",
    language="en"
)
```

### Hindi Messages (हिंदी)
```python
MessageTemplates.medication_reminder(
    patient_name="राहुल कुमार",
    medicine=medicine,
    time="09:00 AM",
    language="hi"
)
```

Supported languages:
- ✅ English (`en`)
- ✅ Hindi (`hi`)
- 🔜 Regional languages (coming soon)

## Troubleshooting

### Issue 1: "Twilio credentials not found"

**Solution:**
```bash
# Verify environment variables are set
echo $TWILIO_ACCOUNT_SID
echo $TWILIO_AUTH_TOKEN

# If empty, set them:
export TWILIO_ACCOUNT_SID="your_sid"
export TWILIO_AUTH_TOKEN="your_token"
```

### Issue 2: "Not a valid phone number"

**Solution:**
- Use international format: `+91XXXXXXXXXX`
- Include country code (+91 for India)
- Remove spaces, dashes, or parentheses

### Issue 3: "Sandbox not authorized"

**Solution:**
1. Open WhatsApp on the recipient's phone
2. Send `join <sandbox-code>` to Twilio's number
3. Wait for confirmation
4. Try sending again

### Issue 4: "Message not received"

**Checklist:**
- ✅ Recipient joined sandbox
- ✅ Phone number format correct
- ✅ Twilio credentials valid
- ✅ Sandbox number matches config
- ✅ Check Twilio console for errors

### Issue 5: "Rate limit exceeded"

**Solution:**
- Sandbox has limits (1 msg/sec, 100 msg/day)
- Add delays between messages
- Upgrade to production number for higher limits

## Production Deployment

### 1. WhatsApp Business API

For production, use WhatsApp Business API:

1. **Apply for access:**
   - Go to Twilio Console → Messaging → WhatsApp
   - Apply for WhatsApp Business API
   - Submit business verification

2. **Get dedicated number:**
   - Purchase a WhatsApp-enabled number
   - Set up message templates
   - Get template approval

3. **Update configuration:**
```python
TWILIO_WHATSAPP_NUMBER = "whatsapp:+919876543210"  # Your number
```

### 2. Template Messages

For production, use approved templates:

```python
# Create template in Twilio Console
# Example: medication_reminder template

await service.send_template_message(
    to=patient.phone,
    template_sid="HXxxxx",
    variables=["Metformin", "500mg", "09:00 AM"]
)
```

### 3. Scheduling System

For automated reminders, integrate with:

**Option A: Google Cloud Tasks**
```python
from google.cloud import tasks_v2

client = tasks_v2.CloudTasksClient()
# Schedule task for specific time
```

**Option B: Celery + Redis**
```python
from celery import Celery

app = Celery('reminder_service', broker='redis://localhost:6379')

@app.task
def send_reminder(patient_id, medicine, time):
    # Send notification
```

### 4. Database Integration

Store notification history:

```sql
CREATE TABLE notification_log (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(50),
    notification_type VARCHAR(50),
    message_sid VARCHAR(100),
    status VARCHAR(20),
    sent_at TIMESTAMP,
    delivered_at TIMESTAMP
);
```

## Cost Estimates

### Twilio Pricing (India)

**Sandbox (Testing):**
- Free with trial credits
- Limited to 1000 messages

**Production:**
- WhatsApp messages: ₹0.35 - ₹0.50 per message
- Session-based: First message starts 24-hour session
- Session messages: Free within 24 hours
- Template messages: ₹0.35 per message

**Estimated Monthly Cost:**
- 1000 patients × 3 reminders/day × 30 days = 90,000 messages
- Cost: ₹31,500 - ₹45,000/month
- With sessions optimization: ~₹15,000/month

## Best Practices

1. **Timing:**
   - Send reminders 30 min before medication time
   - Avoid late-night messages (before 9 PM)
   - Respect patient time zones

2. **Frequency:**
   - Max 3-5 messages per day
   - Allow opt-out mechanism
   - Track user preferences

3. **Content:**
   - Keep messages concise (<1000 chars)
   - Use emojis for better engagement
   - Localize to patient language

4. **Privacy:**
   - Don't include sensitive health info
   - Use secure channels for detailed reports
   - Comply with HIPAA/local regulations

5. **Error Handling:**
   - Retry failed messages (max 3 times)
   - Log all send attempts
   - Alert admins on persistent failures

## Monitoring

### Key Metrics to Track

```python
# Delivery rate
delivery_rate = delivered_messages / sent_messages * 100

# Open rate (24-hour sessions)
open_rate = opened_messages / delivered_messages * 100

# Adherence improvement
adherence_with_reminders - adherence_without_reminders
```

### Alerting

Set up alerts for:
- ⚠️ Delivery rate < 95%
- ⚠️ Failed messages > 5% in 1 hour
- ⚠️ API errors > 10 in 1 hour
- ⚠️ Critical alert not delivered

## Next Steps

1. ✅ Set up Twilio account
2. ✅ Configure environment variables
3. ✅ Run test_notifications.py
4. ✅ Test with your phone number
5. ✅ Integrate with patient database
6. 🔜 Set up scheduling system
7. 🔜 Deploy to production
8. 🔜 Monitor and optimize

## Support

For issues or questions:
- Check Twilio Console logs
- Review notification_results in state
- Run test suite for diagnostics
- Check Twilio status page

---

**Congratulations! Your WhatsApp notification system is ready! 🎉**
