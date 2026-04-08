import os
import aiohttp
import logging
from typing import Optional
from medical_ai_agent.config import config
from langchain_core.messages import SystemMessage, HumanMessage
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry

logger = logging.getLogger(__name__)

# Sarvam language codes reference for English translation mapping
# Supports expanding to all 22 scheduled Indian languages
VALID_SARVAM_CODES = [
    "hi-IN", "bn-IN", "te-IN", "mr-IN", "ta-IN", "ur-IN", 
    "gu-IN", "kn-IN", "ml-IN", "or-IN", "pa-IN", "en-IN"
]

SARVAM_TRANSLATE_URL = "https://api.sarvam.ai/translate"

async def detect_language(text: str) -> str:
    """
    Rapidly detects the language of the incoming text using Gemini 2.5 Flash.
    Returns the corresponding Sarvam language code (e.g., 'hi-IN').
    Defaults to 'en-IN' if English or if detection fails.
    """
    if not text or not text.strip():
        return "en-IN"

    # FAST PATH (Zero LLM Latency): If the text contains purely standard ASCII letters, numbers,
    # and common punctuation, it is almost certainly English (or typed in English script).
    import re as _re_lang
    if _re_lang.match(r'^[\x00-\x7F]+$', text.strip()):
        logger.debug(f"[Latency Opt] Fast-tracked ASCII text to en-IN: '{text[:20]}...'")
        return "en-IN"

    prompt = f"""You are a precise language detection API. 
    Analyze the following text and determine the language. 
    Return ONLY the exact matching language code from this list: {', '.join(VALID_SARVAM_CODES)}.
    If the text is English, return 'en-IN'.
    If the text contains a mix of English and an Indian language (Hinglish/code-mixed), return the Indian language code (e.g., 'hi-IN').
    
    Text: "{text}"
    """

    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        messages = [
            SystemMessage(content="You only output valid Sarvam language codes. No other text."),
            HumanMessage(content=prompt)
        ]
        
        response = await llm.ainvoke(messages)
        content = response.content
        if isinstance(content, list):
            content = " ".join([str(c.get("text", "")) for c in content if isinstance(c, dict)])
            
        detected_code = str(content).strip()
        
        if detected_code in VALID_SARVAM_CODES:
            return detected_code
        else:
            logger.warning(f"Gemini returned invalid language code '{detected_code}'. Defaulting to en-IN.")
            return "en-IN"
            
    except Exception as e:
        logger.error(f"Language detection failed: {e}")
        return "en-IN"

async def translate_inbound(text: str, source_language_code: str) -> str:
    """
    Translates incoming text from a regional language to English (en-IN).
    Uses the Sarvam AI Translate API.
    """
    if not config.SARVAM_API_KEY:
        logger.warning("SARVAM_API_KEY not configured. Skipping inbound translation.")
        # Fallback to returning original text if API key is missing
        return text
        
    if source_language_code == "en-IN" or source_language_code not in VALID_SARVAM_CODES:
        return text

    payload = {
        "input": text,
        "source_language_code": source_language_code,
        "target_language_code": "en-IN",
        "speaker_gender": "Male",
        "mode": "formal",
        "model": "sarvam-translate:v1",
        "enable_preprocessing": True
    }
    
    headers = {
        "Content-Type": "application/json",
        "api-subscription-key": config.SARVAM_API_KEY
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(SARVAM_TRANSLATE_URL, json=payload, headers=headers) as response:
                if response.status == 200:
                    result = await response.json()
                    translated_text = result.get("translated_text", text)
                    print(f"[Translate API] IN: '{text}' ({source_language_code}) -> '{translated_text}' (en-IN)")
                    return translated_text
                else:
                    error_text = await response.text()
                    logger.error(f"Sarvam API INBOUND translation failed: {response.status} - {error_text}")
                    # If Sarvam fails, attempt fallback to Gemini translation
                    return await _fallback_translate(text, source_language_code, "en-IN")
    except Exception as e:
        logger.error(f"Sarvam API INBOUND translation error: {e}")
        return await _fallback_translate(text, source_language_code, "en-IN")

async def translate_outbound(text: str, target_language_code: str) -> str:
    """
    Translates outgoing English text back to the user's regional language.
    Uses the Sarvam AI Translate API.
    """
    if not config.SARVAM_API_KEY:
        logger.warning("SARVAM_API_KEY not configured. Skipping outbound translation.")
        return text
        
    if target_language_code == "en-IN" or target_language_code not in VALID_SARVAM_CODES:
        return text

    # Remove some system markdown to avoid Sarvam confusing markdown for text to translate
    clean_text = text.replace("*", "").replace("_", "")

    payload = {
        "input": clean_text,
        "source_language_code": "en-IN",
        "target_language_code": target_language_code,
        "speaker_gender": "Female", # Sister Nani is female
        "mode": "formal",
        "model": "sarvam-translate:v1",
        "enable_preprocessing": True
    }
    
    headers = {
        "Content-Type": "application/json",
        "api-subscription-key": config.SARVAM_API_KEY
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(SARVAM_TRANSLATE_URL, json=payload, headers=headers) as response:
                if response.status == 200:
                    result = await response.json()
                    translated_text = result.get("translated_text", text)
                    print(f"[Translate API] OUT: '{text[:20]}...' (en-IN) -> '{translated_text[:20]}...' ({target_language_code})")
                    return translated_text
                else:
                    error_text = await response.text()
                    logger.error(f"Sarvam API OUTBOUND translation failed: {response.status} - {error_text}")
                    return await _fallback_translate(text, "en-IN", target_language_code)
    except Exception as e:
        logger.error(f"Sarvam API OUTBOUND translation error: {e}")
        return await _fallback_translate(text, "en-IN", target_language_code)

async def _fallback_translate(text: str, source_code: str, target_code: str) -> str:
    """Fallback translation using Gemini Flash if Sarvam API fails or is missing."""
    print(f"--- FALLBACK TRANSLATION VIA GEMINI ({source_code} to {target_code}) ---")
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.2)
        messages = [
            SystemMessage(content=f"You are a medical translator. Translate the following text from {source_code} to {target_code} accurately. Preserve medical context. Return ONLY the translation, no conversational text."),
            HumanMessage(content=text)
        ]
        response = await llm.ainvoke(messages)
        content = response.content
        if isinstance(content, list):
            content = " ".join([str(c.get("text", "")) for c in content if isinstance(c, dict)])
        return str(content).strip()
    except Exception as e:
        logger.error(f"Fallback translation failed: {e}")
        return text 
