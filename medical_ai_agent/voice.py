import os
import aiohttp
import base64
import logging
import json
import subprocess
from typing import Optional
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

SARVAM_STT_URL = "https://api.sarvam.ai/speech-to-text"
SARVAM_TTS_URL = "https://api.sarvam.ai/text-to-speech"

# Mapping for Sarvam TTS Speakers (can be expanded)
# Options: 'meera', 'pavithra', 'maitreyi', 'arvind', 'amol', 'amertya'
SPEAKER_MAPPING = {
    "hi-IN": "shreya",
    "mr-IN": "rupali",
    "ta-IN": "kavitha",
    "te-IN": "kavitha",
    "kn-IN": "kavitha",
    "gu-IN": "roopa",
    "pa-IN": "shreya",
    "en-IN": "shreya"
}

async def transcribe_audio(audio_path: str, language_code: str = "hi-IN") -> str:
    """
    Transcribes an audio file into text using Sarvam AI STT (Saaras v3).
    Supports multiple Indian languages.
    """
    if not config.SARVAM_API_KEY:
        logger.error("SARVAM_API_KEY is missing. Cannot transcribe audio.")
        return ""

    if not os.path.exists(audio_path):
        logger.error(f"Audio file not found: {audio_path}")
        return ""

    # Saaras v3 is the current recommended model for STT
    data = aiohttp.FormData()
    data.add_field('file', open(audio_path, 'rb'), filename=os.path.basename(audio_path))
    data.add_field('model', 'saaras:v3')
    data.add_field('language_code', language_code)
    data.add_field('mode', 'transcribe')

    headers = {
        "api-subscription-key": config.SARVAM_API_KEY
    }

    try:
        async with aiohttp.ClientSession() as session:
            async with session.post(SARVAM_STT_URL, data=data, headers=headers) as response:
                if response.status == 200:
                    result = await response.json()
                    transcript = result.get("transcript", "")
                    print(f"[Sarvam STT] Transcribed ({language_code}): '{transcript}'")
                    return transcript
                else:
                    error_desc = await response.text()
                    logger.error(f"Sarvam STT failed: {response.status} - {error_desc}")
                    return ""
    except Exception as e:
        logger.error(f"Error calling Sarvam STT: {e}")
        return ""

async def generate_sarvam_tts(text: str, language_code: str, output_path: str) -> Optional[str]:
    """
    Generates a high-quality human-like audio response using Sarvam AI TTS (Bulbul v3).
    Saves the output as an OGG Opus file (optimized for WhatsApp).
    """
    if not config.SARVAM_API_KEY:
        logger.error("SARVAM_API_KEY is missing. Cannot generate TTS.")
        return None

    # Determine speaker based on language
    speaker = SPEAKER_MAPPING.get(language_code, "meera")
    
    import re
    # Strip markdown to prevent model confusion
    clean_text = text.replace("*", "").replace("_", "").replace("#", "")
    
    # Sarvam `bulbul:v3` has a 500 character limit per input string.
    # We will strictly chunk by grabbing up to 450 characters at a time.
    # To avoid cutting words in half, we'll slice at the nearest preceding space.
    chunks = []
    chunk_size = 450
    current_index = 0
    text_length = len(clean_text)

    while current_index < text_length:
        if text_length - current_index <= chunk_size:
            chunks.append(clean_text[current_index:])
            break
            
        # Find a safe breaking point
        break_index = current_index + chunk_size
        # Look backwards for a space so we don't break mid-word
        while break_index > current_index and clean_text[break_index] != " ":
            break_index -= 1
            
        # If no space found (unlikely), just hard break
        if break_index == current_index:
            break_index = current_index + chunk_size
            
        chunks.append(clean_text[current_index:break_index].strip())
        current_index = break_index + 1 # +1 to skip the space itself
        
    if not chunks:
        logger.error("No valid text chunks generated for TTS.")
        return None

    payload = {
        "inputs": chunks,
        "target_language_code": language_code,
        "speaker": speaker,
        "model": "bulbul:v3",
        "speech_sample_rate": 24000,
        "enable_preprocessing": True
    }

    headers = {
        "Content-Type": "application/json",
        "api-subscription-key": config.SARVAM_API_KEY
    }

    try:
        audio_base64_list = []
        async with aiohttp.ClientSession() as session:
            for chunk in chunks:
                payload = {
                    "inputs": [chunk],
                    "target_language_code": language_code,
                    "speaker": speaker,
                    "model": "bulbul:v3",
                    "speech_sample_rate": 24000,
                    "enable_preprocessing": True
                }
                async with session.post(SARVAM_TTS_URL, json=payload, headers=headers) as response:
                    if response.status == 200:
                        result = await response.json()
                        audios = result.get("audios", [])
                        if audios:
                            audio_base64_list.extend(audios)
                        else:
                            logger.error(f"Sarvam TTS success but no audio data for chunk: '{chunk[:30]}...'")
                    else:
                        error_desc = await response.text()
                        logger.error(f"Sarvam TTS failed on chunk: {response.status} - {error_desc}")
                        return None
        
        if not audio_base64_list:
            logger.error("No audio generated from Sarvam TTS across any chunks.")
            return None

        # Sarvam usually returns WAV/PCM. We need to save it and convert to OGG Opus for WhatsApp.
        temp_wav = output_path.replace(".ogg", ".wav")
        import io
        try:
            from pydub import AudioSegment
            combined_audio = None
            
            for b64_audio in audio_base64_list:
                audio_data = base64.b64decode(b64_audio)
                segment = AudioSegment.from_file(io.BytesIO(audio_data), format="wav")
                
                if combined_audio is None:
                    combined_audio = segment
                else:
                    combined_audio += segment
                    
            if combined_audio:
                combined_audio.export(temp_wav, format="wav")
                
        except ImportError:
            logger.warning("pydub not installed, falling back to manual byte stripping (may truncate audio). Run `pip install pydub`")
            with open(temp_wav, "wb") as f:
                for idx, b64_audio in enumerate(audio_base64_list):
                    audio_data = base64.b64decode(b64_audio)
                    if idx == 0:
                        f.write(audio_data)  # Full header
                    else:
                        f.write(audio_data[44:])  # Strip 44-byte WAV header

        # Convert to OGG Opus via ffmpeg
        final_path = await _convert_to_ogg_opus(temp_wav, output_path)
        print(f"[Sarvam TTS] Generated audio for '{text[:30]}...' -> {final_path}")
        return final_path
    except Exception as e:
        logger.error(f"Error calling Sarvam TTS: {e}")
        return None

async def _convert_to_ogg_opus(input_path: str, output_path: str) -> str:
    """Helper to convert WAV to WhatsApp-compatible OGG Opus."""
    import asyncio
    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        
        # WhatsApp strictly prefers OGG container with opus codec for voice notes
        process = await asyncio.create_subprocess_exec(
            ffmpeg_exe, "-y", 
            "-i", input_path, 
            "-c:a", "libopus", 
            "-b:a", "32k", 
            "-ar", "48000", 
            output_path,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE
        )
        stdout, stderr = await process.communicate()
        
        if process.returncode != 0:
            logger.warning(f"FFmpeg conversion failed: {stderr.decode()}. Returning original file.")
            return input_path
            
        if os.path.exists(input_path):
            os.remove(input_path)
            
        return output_path
    except Exception as e:
        logger.warning(f"FFmpeg conversion error: {e}. Returning original file.")
        return input_path
