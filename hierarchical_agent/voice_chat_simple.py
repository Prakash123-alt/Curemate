"""
Simple Voice Chat - Speech-to-Text input with TTS output.
Uses Gemini for chat, speech_recognition for STT, and edge-tts for TTS.
"""

import os
import time
import httpx
import threading
from dotenv import load_dotenv

load_dotenv()

# Try to import libraries
try:
    from google import genai
    from google.genai import types
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    print(" google-genai not installed. Run: pip install google-genai")

try:
    from google.cloud import texttospeech
    GOOGLE_TTS_AVAILABLE = True
except ImportError:
    GOOGLE_TTS_AVAILABLE = False

try:
    import edge_tts
    EDGE_TTS_AVAILABLE = True
except ImportError:
    EDGE_TTS_AVAILABLE = False
    print(" edge-tts not installed. Run: pip install edge-tts")

try:
    import pygame
    pygame.mixer.init()
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False
    print(" pygame not installed. Run: pip install pygame")

try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print(" pyaudio not installed. Run: pip install pyaudio")

# Speech-to-Text
try:
    import speech_recognition as sr
    STT_AVAILABLE = True
except ImportError:
    STT_AVAILABLE = False
    print(" speech_recognition not installed. Run: pip install SpeechRecognition")

# TTS is available if either Google TTS or edge-tts is present
TTS_AVAILABLE = GOOGLE_TTS_AVAILABLE or EDGE_TTS_AVAILABLE


# Language configurations
LANGUAGE_CONFIG = {
    "english": {
        "code": "en",
        "tts_voice": "en-US-JennyNeural",
        "stt_code": "en-US",
        "instruction": "Respond in English."
    },
    "hindi": {
        "code": "hi",
        "tts_voice": "hi-IN-SwaraNeural",
        "stt_code": "hi-IN",
        "instruction": "Respond in Hindi (हिंदी). Use Hindi script for text."
    },
    "telugu": {
        "code": "te",
        "tts_voice": "te-IN-MohanNeural",
        "stt_code": "te-IN",
        "instruction": "Respond in Telugu (తెలుగు). Use Telugu script for text."
    }
}

def build_system_prompt(
    user_name: str = "Patient",
    user_age: int = 45,
    conditions: list = None,
    symptoms: str = "",
    medications: list = None,
    language: str = "english",
) -> str:
    """Build personalized system prompt for CureMate."""
    conditions = conditions or []
    medications = medications or []
    
    # Get language config
    lang_config = LANGUAGE_CONFIG.get(language.lower(), LANGUAGE_CONFIG["english"])
    
    parts = ["You are CureMate, a friendly AI health companion."]
    parts.append("Keep responses short and conversational (2-4 sentences).")
    parts.append(lang_config["instruction"])
    
    # CRITICAL: Medication information instructions with examples
    parts.append("IMPORTANT: You MUST provide helpful medication information when asked.")
    parts.append("When asked about a medication, ALWAYS explain its purpose, generic name, uses, and common side effects.")
    parts.append("NEVER say 'I cannot provide information' or 'ask your doctor' as your entire response.")
    parts.append("Always provide the drug information FIRST, then suggest consulting a doctor for personal advice.")
    
    if user_name:
        parts.append(f"Patient: {user_name}, Age {user_age}.")
    
    if conditions:
        parts.append(f"Conditions: {', '.join(conditions)}.")
    
    if symptoms:
        parts.append(f"Current concern: {symptoms}.")
    
    if medications:
        med_str = ', '.join([f"{m.get('name', m)}" for m in medications])
        parts.append(f"Medications: {med_str}.")
    
    
    return " ".join(parts)


class SimpleVoiceChat:
    """Speech-to-Text input + TTS output voice chat."""
    
    def __init__(self, system_prompt: str = None, language: str = "english"):
        self.system_prompt = system_prompt or build_system_prompt()
        self.language = language.lower()
        self.gemini_client = None
        self.tts_client = None
        self.audio_out = None
        self.recognizer = None
        self.microphone = None
        self.conversation_history = []
        
    def _init(self):
        """Initialize clients."""
        api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_CLOUD_API_KEY")
        if not api_key:
            raise ValueError("Set GOOGLE_API_KEY environment variable")
        
        self.gemini_client = genai.Client(api_key=api_key)
        
        # Try to init Google TTS (optional, requires credentials)
        if GOOGLE_TTS_AVAILABLE and os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
            try:
                self.tts_client = texttospeech.TextToSpeechClient()
                print(" Google Cloud TTS initialized")
            except:
                self.tts_client = None
        else:
            self.tts_client = None
        
        # edge-tts is used directly in _speak (free, no setup needed)
        if EDGE_TTS_AVAILABLE:
            print(" Using edge-tts (free TTS)")
        
        # Initialize STT (Speech-to-Text)
        if STT_AVAILABLE:
            self.recognizer = sr.Recognizer()
            self.microphone = sr.Microphone()
            # Adjust for ambient noise
            with self.microphone as source:
                self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            print(" Speech-to-Text enabled (press Enter to speak)")
        
        if PYAUDIO_AVAILABLE:
            self.audio_out = pyaudio.PyAudio()
            
    def _close(self):
        """Close clients."""
        if self.audio_out:
            self.audio_out.terminate()
            
    def _listen(self, timeout: int = 5) -> str:
        """Listen to microphone and return transcribed text."""
        if not STT_AVAILABLE or not self.recognizer:
            return input(" You: ").strip()
        
        # Get STT language code
        lang_config = LANGUAGE_CONFIG.get(self.language, LANGUAGE_CONFIG["english"])
        stt_lang = lang_config.get("stt_code", "en-US")
        
        print(" Listening... (speak now)")
        
        try:
            with self.microphone as source:
                # Listen with timeout
                audio = self.recognizer.listen(source, timeout=timeout, phrase_time_limit=10)
            
            print(" Processing speech...")
            
            # Recognize using Google Speech Recognition (free)
            text = self.recognizer.recognize_google(audio, language=stt_lang)
            print(f" You said: {text}")
            return text
            
        except sr.WaitTimeoutError:
            print(" No speech detected. Please try again.")
            return ""
        except sr.UnknownValueError:
            print(" Could not understand. Please speak clearly.")
            return ""
        except sr.RequestError as e:
            print(f" STT Error: {e}")
            # Fallback to text input
            return input(" Type instead: ").strip()
        except Exception as e:
            print(f" Error: {e}")
            return ""
            
    def _generate_response(self, user_input: str, max_retries: int = 3) -> str:
        """Generate response using Gemini with retry logic and model fallback."""
        self.conversation_history.append(f"Patient: {user_input}")
        
        # Build prompt
        prompt = f"{self.system_prompt}\n\n"
        prompt += "\n".join(self.conversation_history[-6:])
        prompt += "\nCureMate:"
        
        # Try multiple models in order (fallback if rate limited)
        models = ["gemini-2.5-flash", "gemini-1.5-flash", "gemini-1.5-pro"]
        
        for model in models:
            last_error = None
            for attempt in range(max_retries):
                try:
                    response = self.gemini_client.models.generate_content(
                        model=model,
                        contents=prompt
                    )
                    
                    ai_response = response.text.strip()
                    self.conversation_history.append(f"CureMate: {ai_response}")
                    
                    return ai_response
                    
                except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.TimeoutException) as e:
                    last_error = e
                    wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                    print(f"  Connection error, retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                    time.sleep(wait_time)
                except Exception as e:
                    error_str = str(e)
                    
                    # Handle rate limit (429) errors - try next model
                    if "429" in error_str or "RESOURCE_EXHAUSTED" in error_str:
                        print(f"  Rate limit on {model}, trying fallback model...")
                        break  # Exit retry loop, try next model
                    
                    # Check if it's a network-related error
                    if "RemoteProtocolError" in error_str or "disconnected" in error_str.lower():
                        last_error = e
                        wait_time = 2 ** attempt
                        print(f"  Connection error, retrying in {wait_time}s... ({attempt + 1}/{max_retries})")
                        time.sleep(wait_time)
                    else:
                        raise
        
        # All models failed
        raise ConnectionError(f"All Gemini models rate limited. Wait a minute and try again.")
        
    def _speak(self, text: str):
        """Speak text using TTS or print only."""
        print(f" AI: {text}")
        
        try:
            # Try edge-tts first (free, no credentials needed)
            if EDGE_TTS_AVAILABLE:
                import asyncio
                import tempfile
                import subprocess
                
                # Run edge-tts async
                async def _synthesize():
                    # Get voice for selected language
                    lang_config = LANGUAGE_CONFIG.get(self.language, LANGUAGE_CONFIG["english"])
                    voice = lang_config["tts_voice"]
                    communicate = edge_tts.Communicate(text, voice)
                    with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                        await communicate.save(tmp.name)
                        return tmp.name
                
                # Get audio file
                audio_file = asyncio.run(_synthesize())
                
                # Play using pygame (cross-platform, handles MP3)
                try:
                    if PYGAME_AVAILABLE:
                        pygame.mixer.music.load(audio_file)
                        pygame.mixer.music.play()
                        # Wait for playback to finish
                        while pygame.mixer.music.get_busy():
                            time.sleep(0.1)
                    else:
                        # Fallback: open with default media player
                        import platform
                        if platform.system() == "Windows":
                            os.startfile(audio_file)
                            time.sleep(3)
                        else:
                            subprocess.run(["mpv", "--no-video", "--really-quiet", audio_file], timeout=30)
                finally:
                    if os.path.exists(audio_file):
                        try:
                            os.remove(audio_file)
                        except:
                            pass
                    
            # Fallback to Google Cloud TTS if edge-tts not available
            elif self.tts_client and self.audio_out:
                synthesis_input = texttospeech.SynthesisInput(text=text)
                voice = texttospeech.VoiceSelectionParams(
                    language_code="en-US",
                    name="en-US-Neural2-F",
                )
                audio_config = texttospeech.AudioConfig(
                    audio_encoding=texttospeech.AudioEncoding.LINEAR16,
                    sample_rate_hertz=24000,
                )
                
                response = self.tts_client.synthesize_speech(
                    input=synthesis_input,
                    voice=voice,
                    audio_config=audio_config
                )
                
                # Play audio
                stream = self.audio_out.open(
                    format=pyaudio.paInt16,
                    channels=1,
                    rate=24000,
                    output=True
                )
                try:
                    stream.write(response.audio_content)
                finally:
                    stream.stop_stream()
                    stream.close()
                    
        except Exception as e:
            print(f" TTS error: {e}")
                
    def run(self):
        """Run the chat session."""
        if not GENAI_AVAILABLE:
            raise RuntimeError("Install: pip install google-genai")
            
        self._init()
        
        print("=" * 50)
        print(" CureMate Voice Chat (STT + TTS)")
        print("=" * 50)
        if STT_AVAILABLE:
            print("Press ENTER to speak, or type your message.")
        else:
            print("Type your message and press Enter.")
        print("Type 'exit' or 'quit' to end.")
        print("=" * 50)
        
        # Initial greeting in selected language
        greeting = GREETINGS.get(self.language, GREETINGS["english"])
        self._speak(greeting)
        
        try:
            while True:
                # Get user input - voice or text
                if STT_AVAILABLE:
                    print("\n Press ENTER to speak, or type your message:")
                    user_input = input(" You: ").strip()
                    
                    # If user just pressed Enter, listen for voice
                    if not user_input:
                        user_input = self._listen()
                else:
                    user_input = input("\n You: ").strip()
                
                if not user_input:
                    continue
                    
                if user_input.lower() in ['exit', 'quit', 'bye']:
                    goodbye = GOODBYES.get(self.language, GOODBYES["english"])
                    self._speak(goodbye)
                    break
                    
                try:
                    response = self._generate_response(user_input)
                    self._speak(response)
                except ConnectionError as e:
                    print(f"\n Connection lost: {e}")
                    print("Please check your internet and try again.\n")
                except Exception as e:
                    print(f"\n Error: {e}")
                    print("Please try again.\n")
                
        except KeyboardInterrupt:
            print("\n⏹️  Stopped.")
        finally:
            self._close()


# Greetings in different languages
GREETINGS = {
    "english": "Hello! I'm CureMate, your health companion. How can I help you today?",
    "hindi": "नमस्ते! मैं क्योरमेट हूं, आपका स्वास्थ्य साथी। मैं आज आपकी कैसे मदद कर सकता हूं?",
    "telugu": "నమస్కారం! నేను క్యూర్‌మేట్, మీ ఆరోగ్య సహచరుడిని. నేను ఈరోజు మీకు ఎలా సహాయం చేయగలను?"
}

GOODBYES = {
    "english": "Goodbye! Take care of your health.",
    "hindi": "अलविदा! अपने स्वास्थ्य का ध्यान रखें।",
    "telugu": "వీడ్కోలు! మీ ఆరోగ్యం మీ చూపుకోండి."
}

def main():
    print("=" * 50)
    print("📋 Quick Setup")
    print("=" * 50)
    
    # Get user info interactively
    user_name = input("Enter your name: ").strip() or "Patient"
    try:
        user_age = int(input("Enter your age: ").strip() or "30")
    except ValueError:
        user_age = 30
    
    # Language selection
    print("\nSelect Language / భాష ఎంచుకోండి / भाषा चुनें:")
    print("  1. English")
    print("  2. Hindi (हिंदी)")
    print("  3. Telugu (తెలుగు)")
    
    lang_choice = input("Enter choice (1/2/3): ").strip() or "1"
    language_map = {"1": "english", "2": "hindi", "3": "telugu"}
    language = language_map.get(lang_choice, "english")
    
    patient_data = {
        "user_name": user_name,
        "user_age": user_age,
        "conditions": [],
        "symptoms": "",
        "medications": [],
        "language": language,
    }
    
    print(f"\nWelcome, {user_name}! Language: {language.title()}\n")
    
    system_prompt = build_system_prompt(**patient_data)
    chat = SimpleVoiceChat(system_prompt=system_prompt, language=language)
    chat.run()


if __name__ == "__main__":
    main()
