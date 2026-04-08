"""
WhatsApp Notification Service using Twilio

This module handles sending WhatsApp notifications to patients for:
- Medication reminders
- Clinical warnings
- Follow-up alerts
- Appointment reminders
"""

import logging
from typing import Optional, Dict, List
from datetime import datetime, timedelta
import asyncio
from twilio.rest import Client
from twilio.base.exceptions import TwilioRestException

from medical_ai_agent.config import (
    TWILIO_ACCOUNT_SID,
    TWILIO_AUTH_TOKEN,
    TWILIO_WHATSAPP_NUMBER,
    ENABLE_NOTIFICATIONS,
    MAX_RETRIES,
    RETRY_DELAY
)

logger = logging.getLogger(__name__)


class WhatsAppService:
    """Handles WhatsApp messaging via Twilio API."""
    
    def __init__(self):
        """Initialize Twilio client."""
        self.enabled = ENABLE_NOTIFICATIONS
        self.from_number = TWILIO_WHATSAPP_NUMBER
        
        if self.enabled:
            try:
                self.client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
                logger.info("WhatsApp service initialized successfully")
            except Exception as e:
                logger.error(f"Failed to initialize Twilio client: {e}")
                self.enabled = False
                self.client = None
        else:
            self.client = None
            logger.info("WhatsApp notifications are disabled")
    
    async def send_message(
        self,
        to_number: str,
        message: str,
        retry: int = 0
    ) -> Dict[str, any]:
        """
        Send a WhatsApp message to a phone number.
        
        Args:
            to_number: Phone number in format +91XXXXXXXXXX
            message: Message text to send
            retry: Current retry attempt (internal use)
        
        Returns:
            Dict with status, message_sid, and error (if any)
        """
        if not self.enabled or not self.client:
            logger.warning("WhatsApp service is disabled. Message not sent.")
            return {
                "status": "disabled",
                "message": "WhatsApp notifications are disabled",
                "message_sid": None
            }
        
        # Format phone number for WhatsApp
        if not to_number.startswith("whatsapp:"):
            # Ensure +91 country code for India
            if not to_number.startswith("+"):
                to_number = f"+91{to_number}"
            to_number = f"whatsapp:{to_number}"
        
        try:
            # Send message via Twilio
            logger.info(f"Sending WhatsApp message to {to_number}")
            
            # Run Twilio API call in executor to avoid blocking
            loop = asyncio.get_event_loop()
            twilio_message = await loop.run_in_executor(
                None,
                lambda: self.client.messages.create(
                    body=message,
                    from_=self.from_number,
                    to=to_number
                )
            )
            
            logger.info(f"Message sent successfully. SID: {twilio_message.sid}")
            
            return {
                "status": "sent",
                "message_sid": twilio_message.sid,
                "to": to_number,
                "timestamp": datetime.now().isoformat()
            }
            
        except TwilioRestException as e:
            logger.error(f"Twilio API error: {e.msg} (Code: {e.code})")
            
            # Retry on specific error codes
            if retry < MAX_RETRIES and e.code in [20429, 21211, 30001]:
                logger.info(f"Retrying... Attempt {retry + 1}/{MAX_RETRIES}")
                await asyncio.sleep(RETRY_DELAY)
                return await self.send_message(to_number, message, retry + 1)
            
            return {
                "status": "failed",
                "error": f"Twilio error: {e.msg}",
                "error_code": e.code,
                "message_sid": None
            }
            
        except Exception as e:
            logger.error(f"Unexpected error sending WhatsApp message: {e}")
            return {
                "status": "failed",
                "error": str(e),
                "message_sid": None
            }
    
    async def send_bulk_messages(
        self,
        recipients: List[Dict[str, str]]
    ) -> List[Dict[str, any]]:
        """
        Send messages to multiple recipients.
        
        Args:
            recipients: List of dicts with 'phone' and 'message' keys
        
        Returns:
            List of status dicts for each message
        """
        tasks = [
            self.send_message(recipient['phone'], recipient['message'])
            for recipient in recipients
        ]
        
        results = await asyncio.gather(*tasks, return_exceptions=True)
        
        # Process results
        processed_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                processed_results.append({
                    "status": "error",
                    "error": str(result),
                    "recipient": recipients[i]['phone']
                })
            else:
                processed_results.append(result)
        
        return processed_results
    
    async def get_message_status(self, message_sid: str) -> Dict[str, any]:
        """
        Check the delivery status of a sent message.
        
        Args:
            message_sid: Twilio message SID
        
        Returns:
            Dict with status information
        """
        if not self.enabled or not self.client:
            return {"status": "disabled"}
        
        try:
            loop = asyncio.get_event_loop()
            message = await loop.run_in_executor(
                None,
                lambda: self.client.messages(message_sid).fetch()
            )
            
            return {
                "status": message.status,
                "error_code": message.error_code,
                "error_message": message.error_message,
                "date_sent": message.date_sent.isoformat() if message.date_sent else None,
                "date_updated": message.date_updated.isoformat() if message.date_updated else None
            }
            
        except Exception as e:
            logger.error(f"Error fetching message status: {e}")
            return {"status": "error", "error": str(e)}
    
    def format_phone_number(self, phone: str) -> str:
        """
        Format phone number for WhatsApp.
        
        Args:
            phone: Phone number (can be with or without country code)
        
        Returns:
            Formatted phone number with +91 country code
        """
        # Remove spaces, dashes, and parentheses
        phone = phone.replace(" ", "").replace("-", "").replace("(", "").replace(")", "")
        
        # Add country code if missing
        if not phone.startswith("+"):
            if phone.startswith("91"):
                phone = f"+{phone}"
            else:
                phone = f"+91{phone}"
        
        return phone


# Singleton instance
_whatsapp_service = None

def get_whatsapp_service() -> WhatsAppService:
    """Get or create WhatsApp service singleton."""
    global _whatsapp_service
    if _whatsapp_service is None:
        _whatsapp_service = WhatsAppService()
    return _whatsapp_service
