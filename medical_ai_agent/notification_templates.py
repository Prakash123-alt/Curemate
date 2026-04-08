"""
WhatsApp Message Templates

Provides pre-formatted message templates for different notification types
in multiple languages (English and Hindi).
"""

from typing import Dict, List
from datetime import datetime
from medical_ai_agent.models import Medicine, ClinicalAssessment


class MessageTemplates:
    """Message templates for WhatsApp notifications."""
    
    # Language-specific greetings
    GREETINGS = {
        "en": {
            "morning": "Good morning",
            "afternoon": "Good afternoon",
            "evening": "Good evening",
            "night": "Good night"
        },
        "hi": {
            "morning": "सुप्रभात",
            "afternoon": "नमस्ते",
            "evening": "शुभ संध्या",
            "night": "शुभ रात्रि"
        }
    }
    
    @staticmethod
    def get_greeting(language: str = "en") -> str:
        """Get time-appropriate greeting."""
        hour = datetime.now().hour
        
        if 5 <= hour < 12:
            time_of_day = "morning"
        elif 12 <= hour < 17:
            time_of_day = "afternoon"
        elif 17 <= hour < 21:
            time_of_day = "evening"
        else:
            time_of_day = "night"
        
        return MessageTemplates.GREETINGS.get(language, {}).get(time_of_day, "Hello")
    
    @staticmethod
    def medication_reminder(
        patient_name: str,
        medicine: Medicine,
        time: str,
        language: str = "en"
    ) -> str:
        """Generate medication reminder message."""
        
        greeting = MessageTemplates.get_greeting(language)
        
        if language == "hi":
            return f"""🔔 *दवा का अनुस्मारक*

{greeting} {patient_name} जी,

यह आपकी दवा लेने का समय है:

💊 *दवा:* {medicine.name}
⚡ *खुराक:* {medicine.strength or 'निर्धारित अनुसार'}
⏰ *समय:* {time}
📋 *निर्देश:* {medicine.instructions or 'डॉक्टर के निर्देशानुसार'}

कृपया समय पर दवा लें और स्वस्थ रहें! 🌟

अधिक जानकारी के लिए CureMate ऐप खोलें।

- टीम CureMate 🏥"""
        
        # English template
        return f"""🔔 *Medication Reminder*

{greeting} {patient_name},

It's time to take your medication:

💊 *Medicine:* {medicine.name}
⚡ *Dosage:* {medicine.strength or 'As prescribed'}
⏰ *Time:* {time}
📋 *Instructions:* {medicine.instructions or 'As per doctor\'s advice'}

Please take your medication on time and stay healthy! 🌟

Open CureMate app for more details.

- Team CureMate 🏥"""
    
    @staticmethod
    def daily_medication_schedule(
        patient_name: str,
        medicines: List[Medicine],
        language: str = "en"
    ) -> str:
        """Generate daily medication schedule message."""
        
        greeting = MessageTemplates.get_greeting(language)
        
        if language == "hi":
            medicines_text = "\n".join([
                f"{i+1}. {med.name} - {med.strength or 'निर्धारित'} | "
                f"{med.frequency or 'आवश्यकतानुसार'} | "
                f"{med.instructions or 'भोजन के साथ'}"
                for i, med in enumerate(medicines)
            ])
            
            return f"""📅 *आज की दवाओं की सूची*

{greeting} {patient_name} जी,

आज आपको ये दवाएं लेनी हैं:

{medicines_text}

💡 *याद रखें:*
- समय पर दवा लें
- खाली पेट न लें (जब तक निर्देश न हो)
- पानी के साथ लें

स्वस्थ रहें! 🌸

- टीम CureMate 🏥"""
        
        # English template
        medicines_text = "\n".join([
            f"{i+1}. {med.name} - {med.strength or 'Prescribed'} | "
            f"{med.frequency or 'As needed'} | "
            f"{med.instructions or 'With food'}"
            for i, med in enumerate(medicines)
        ])
        
        return f"""📅 *Today's Medication Schedule*

{greeting} {patient_name},

Here are your medications for today:

{medicines_text}

💡 *Remember:*
- Take medicines on time
- Don't skip meals (unless advised)
- Stay hydrated

Stay healthy! 🌸

- Team CureMate 🏥"""
    
    @staticmethod
    def clinical_warning(
        patient_name: str,
        assessment: ClinicalAssessment,
        language: str = "en"
    ) -> str:
        """Generate clinical warning message."""
        
        if language == "hi":
            warnings = "\n".join([f"⚠️ {risk}" for risk in assessment.risks_identified])
            
            return f"""🚨 *महत्वपूर्ण चिकित्सा सूचना*

{patient_name} जी,

आपके नुस्खे की समीक्षा में कुछ महत्वपूर्ण बातें सामने आई हैं:

{warnings}

📋 *सुझाव:*
{assessment.triage_instructions}

⚠️ कृपया जल्द से जल्द अपने डॉक्टर से संपर्क करें।

यदि आपातकालीन स्थिति है, तो तुरंत 108 पर कॉल करें।

- टीम CureMate 🏥"""
        
        # English template
        warnings = "\n".join([f"⚠️ {risk}" for risk in assessment.risks_identified])
        
        return f"""🚨 *Important Clinical Alert*

{patient_name},

Our review of your prescription has identified some important concerns:

{warnings}

📋 *Recommendations:*
{assessment.triage_instructions}

⚠️ Please contact your doctor as soon as possible.

If this is an emergency, call 108 immediately.

- Team CureMate 🏥"""
    
    @staticmethod
    def critical_alert(
        patient_name: str,
        alert_message: str,
        language: str = "en"
    ) -> str:
        """Generate critical emergency alert."""
        
        if language == "hi":
            return f"""🆘 *आपातकालीन चेतावनी*

{patient_name} जी,

🚨 *तुरंत ध्यान दें*

{alert_message}

⚡ *तुरंत कार्रवाई करें:*
1. तुरंत अपने डॉक्टर को कॉल करें
2. या आपातकालीन नंबर 108 पर कॉल करें
3. निकटतम अस्पताल जाएं

⏰ देरी न करें - यह गंभीर हो सकता है!

- टीम CureMate 🏥"""
        
        # English template
        return f"""🆘 *CRITICAL ALERT*

{patient_name},

🚨 *IMMEDIATE ATTENTION REQUIRED*

{alert_message}

⚡ *Take Action NOW:*
1. Call your doctor immediately
2. OR call Emergency Services: 108
3. Go to nearest hospital

⏰ Do not delay - this could be serious!

- Team CureMate 🏥"""
    
    @staticmethod
    def refill_reminder(
        patient_name: str,
        medicine_name: str,
        days_remaining: int,
        language: str = "en"
    ) -> str:
        """Generate medication refill reminder."""
        
        if language == "hi":
            return f"""💊 *दवा फिर से भरवाने का अनुस्मारक*

{patient_name} जी,

आपकी दवा *{medicine_name}* केवल *{days_remaining} दिन* के लिए बची है।

कृपया समय पर दवा की पुनः आपूर्ति सुनिश्चित करें:
- अपने डॉक्टर से नया नुस्खा लें
- या फार्मेसी से संपर्क करें

समय पर दवा लेना जारी रखें! 🌟

- टीम CureMate 🏥"""
        
        # English template
        return f"""💊 *Medication Refill Reminder*

{patient_name},

Your medication *{medicine_name}* has only *{days_remaining} days* remaining.

Please ensure timely refill:
- Get a new prescription from your doctor
- Or contact your pharmacy

Don't let your medication run out! 🌟

- Team CureMate 🏥"""
    
    @staticmethod
    def appointment_reminder(
        patient_name: str,
        appointment_date: str,
        doctor_name: str,
        language: str = "en"
    ) -> str:
        """Generate appointment reminder."""
        
        if language == "hi":
            return f"""📅 *अपॉइंटमेंट का अनुस्मारक*

{patient_name} जी,

आपकी डॉक्टर से मुलाकात की याद दिला रहे हैं:

👨‍⚕️ *डॉक्टर:* {doctor_name}
📆 *तारीख:* {appointment_date}

कृपया याद रखें:
- समय पर पहुंचें
- अपनी सभी दवाएं साथ लाएं
- पिछली रिपोर्ट्स न भूलें

- टीम CureMate 🏥"""
        
        # English template
        return f"""📅 *Appointment Reminder*

{patient_name},

Reminder for your upcoming doctor's appointment:

👨‍⚕️ *Doctor:* {doctor_name}
📆 *Date:* {appointment_date}

Please remember to:
- Arrive on time
- Bring all your medications
- Carry previous reports

- Team CureMate 🏥"""
    
    @staticmethod
    def missed_dose_alert(
        patient_name: str,
        medicine_name: str,
        missed_time: str,
        language: str = "en"
    ) -> str:
        """Generate missed dose alert."""
        
        if language == "hi":
            return f"""⏰ *छूटी हुई खुराक*

{patient_name} जी,

आप अपनी दवा *{medicine_name}* ({missed_time}) लेना भूल गए।

यदि अभी भी संभव है:
✅ अब जितनी जल्दी हो सके ले लें
✅ अगली खुराक सामान्य समय पर

⚠️ डबल डोज़ न लें

नियमित रहें! 💪

- टीम CureMate 🏥"""
        
        # English template
        return f"""⏰ *Missed Dose Alert*

{patient_name},

You missed your dose of *{medicine_name}* (scheduled at {missed_time}).

If still applicable:
✅ Take it as soon as possible
✅ Continue with next dose at regular time

⚠️ Do not double the dose

Stay consistent! 💪

- Team CureMate 🏥"""
    
    @staticmethod
    def adherence_report(
        patient_name: str,
        adherence_percentage: float,
        missed_count: int,
        language: str = "en"
    ) -> str:
        """Generate medication adherence report."""
        
        emoji = "🌟" if adherence_percentage >= 90 else "⚡" if adherence_percentage >= 70 else "⚠️"
        
        if language == "hi":
            return f"""{emoji} *साप्ताहिक दवा रिपोर्ट*

{patient_name} जी,

पिछले सप्ताह आपकी दवा अनुपालन: *{adherence_percentage:.1f}%*

📊 छूटी हुई खुराक: {missed_count}

{"बहुत बढ़िया! ऐसे ही जारी रखें! 🎉" if adherence_percentage >= 90 
 else "बेहतर हो सकता है। समय पर दवा लें। 💪"
 if adherence_percentage >= 70 
 else "कृपया दवा नियमित रूप से लें। यह महत्वपूर्ण है! ⚠️"}

- टीम CureMate 🏥"""
        
        # English template
        return f"""{emoji} *Weekly Medication Report*

{patient_name},

Your medication adherence last week: *{adherence_percentage:.1f}%*

📊 Missed doses: {missed_count}

{"Excellent! Keep up the great work! 🎉" if adherence_percentage >= 90 
 else "Good, but can improve. Stay consistent! 💪"
 if adherence_percentage >= 70 
 else "Please take your medications regularly. It's important! ⚠️"}

- Team CureMate 🏥"""


def format_medicine_list(medicines: List[Medicine], language: str = "en") -> str:
    """Format a list of medicines into readable text."""
    if not medicines:
        return "No medicines" if language == "en" else "कोई दवा नहीं"
    
    formatted = []
    for i, med in enumerate(medicines, 1):
        if language == "hi":
            formatted.append(
                f"{i}. {med.name} ({med.strength or 'निर्धारित'}) - "
                f"{med.frequency or 'आवश्यकतानुसार'}"
            )
        else:
            formatted.append(
                f"{i}. {med.name} ({med.strength or 'Prescribed'}) - "
                f"{med.frequency or 'As needed'}"
            )
    
    return "\n".join(formatted)
