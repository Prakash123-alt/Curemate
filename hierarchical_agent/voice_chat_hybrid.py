"""
Hybrid Voice Chat - Uses Google Cloud STT + Gemini Text + Google Cloud TTS.

More reliable than Live API for voice conversations.
"""

import os
import asyncio
import queue
import re
import threading
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# Audio constants
RATE = 16000
CHUNK = int(RATE / 10)  # 100ms
CHANNELS = 1

# Try to import audio libraries
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("⚠️  pyaudio not installed. Run: pip install pyaudio")

# Try to import Google Cloud Speech
try:
    from google.cloud import speech
    SPEECH_AVAILABLE = True
except ImportError:
    SPEECH_AVAILABLE = False
    print("⚠️  google-cloud-speech not installed. Run: pip install google-cloud-speech")

# Try to import Google Cloud TTS
try:
    from google.cloud import texttospeech
    TTS_AVAILABLE = True
except ImportError:
    TTS_AVAILABLE = False
    print("⚠️  google-cloud-texttospeech not installed. Run: pip install google-cloud-texttospeech")

# Try to import Google GenAI for Gemini
try:
    from google import genai
    GENAI_AVAILABLE = True
except ImportError:
    GENAI_AVAILABLE = False
    print("⚠️  google-genai not installed. Run: pip install google-genai")


def build_system_prompt(
    user_name: str = "Patient",
    user_age: int = 45,
    user_gender: str = None,
    conditions: list = None,
    allergies: list = None,
    symptoms: str = "",
    medications: list = None,
    mood: str = None,
    pain_level: int = 0,
    persona: str = "coach"
) -> str:
    """Build personalized system prompt for CureMate."""
    conditions = conditions or []
    allergies = allergies or []
    medications = medications or []
    
    parts = ["You are CureMate, a real-time AI health recovery companion."]
    
    if persona == "companion":
        parts.append("Tone: warm, empathetic, gentle.")
    else:
        parts.append("Tone: precise, clinical, concise.")
    
    if user_name:
        parts.append(f"Patient: {user_name}, Age {user_age}{f', {user_gender}' if user_gender else ''}.")
    
    if conditions:
        parts.append(f"Conditions: {', '.join(conditions)}.")
    
    if allergies:
        parts.append(f"Allergies: {', '.join(allergies)}.")
    
    if symptoms:
        parts.append(f"Current concern: {symptoms}.")
    
    if medications:
        med_str = ', '.join([f"{m.get('name', m)} {m.get('dosage', '')}" for m in medications])
        parts.append(f"Medications: {med_str}.")
    
    if mood:
        parts.append(f"Mood today: {mood}.")
    
    if pain_level > 0:
        parts.append(f"Pain level: {pain_level}/10.")
    
    parts.append("Keep responses short and conversational (2-3 sentences max). Always recommend emergency services for life-threatening situations.")
    
    return " ".join(parts)


class MicrophoneStream:
    """Opens a recording stream as a generator yielding the audio chunks."""
    
    def __init__(self, rate: int = RATE, chunk: int = CHUNK) -> None:
        self._rate = rate
        self._chunk = chunk
        self._buff = queue.Queue()
        self.closed = True
        self._audio_interface = None
        self._audio_stream = None
        
    def __enter__(self) -> 'MicrophoneStream':
        self._audio_interface = pyaudio.PyAudio()
        self._audio_stream = self._audio_interface.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=self._rate,
            input=True,
            frames_per_buffer=self._chunk,
            stream_callback=self._fill_buffer,
        )
        self.closed = False
        return self
        
    def __exit__(self, type, value, traceback) -> None:
        self._audio_stream.stop_stream()
        self._audio_stream.close()
        self.closed = True
        self._buff.put(None)
        self._audio_interface.terminate()
        
    def _fill_buffer(self, in_data, frame_count, time_info, status_flags):
        """Continuously collect data from the audio stream."""
        self._buff.put(in_data)
        return None, pyaudio.paContinue
        
    def generator(self):
        """Generates audio chunks from the stream."""
        while not self.closed:
            chunk = self._buff.get()
            if chunk is None:
                return
            data = [chunk]
            while True:
                try:
                    chunk = self._buff.get(block=False)
                    if chunk is None:
                        return
                    data.append(chunk)
                except queue.Empty:
                    break
            yield b"".join(data)


class HybridVoiceChat:
    """Voice chat using STT + Gemini + TTS."""
    
    def __init__(
        self,
        system_prompt: str = None,
        gemini_model: str = "gemini-2.5-flash-preview-05-20",
        tts_voice_name: str = "en-US-Neural2-F",
        tts_language_code: str = "en-US"
    ):
        self.system_prompt = system_prompt or build_system_prompt()
        self.gemini_model = gemini_model
        self.tts_voice_name = tts_voice_name
        self.tts_language_code = tts_language_code
        
        # Clients
        self.speech_client = None
        self.tts_client = None
        self.gemini_client = None
        
        # Audio
        self.audio_out = None
        self.conversation_history = []
        
    def _init_clients(self):
        """Initialize all API clients."""
        if SPEECH_AVAILABLE:
            self.speech_client = speech.SpeechClient()
        
        if TTS_AVAILABLE:
            self.tts_client = texttospeech.TextToSpeechClient()
            
        if GENAI_AVAILABLE:
            api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_CLOUD_API_KEY")
            self.gemini_client = genai.Client(api_key=api_key)
            
        self.audio_out = pyaudio.PyAudio()
        
    def _close_clients(self):
        """Close all clients."""
        if self.audio_out:
            self.audio_out.terminate()
            
    def _transcribe(self) -> Optional[str]:
        """Transcribe speech from microphone."""
        config = speech.RecognitionConfig(
            encoding=speech.RecognitionConfig.AudioEncoding.LINEAR16,
            sample_rate_hertz=RATE,
            language_code="en-US",
            enable_automatic_punctuation=True,
        )
        
        streaming_config = speech.StreamingRecognitionConfig(
            config=config,
            interim_results=True,
        )
        
        print("🎤 Listening... (speak clearly, pause when done)")
        
        with MicrophoneStream(RATE, CHUNK) as stream:
            audio_generator = stream.generator()
            requests = (
                speech.StreamingRecognizeRequest(audio_content=content)
                for content in audio_generator
            )
            responses = self.speech_client.streaming_recognize(streaming_config, requests)
            
            transcript = self._listen_print_loop(responses)
            return transcript
            
    def _listen_print_loop(self, responses) -> Optional[str]:
        """Process transcription responses."""
        num_chars_printed = 0
        final_transcript = None
        
        for response in responses:
            if not response.results:
                continue
                
            result = response.results[0]
            if not result.alternatives:
                continue
                
            transcript = result.alternatives[0].transcript
            
            # Display interim results
            overwrite_chars = " " * (num_chars_printed - len(transcript))
            
            if not result.is_final:
                sys.stdout.write(f"\r📝 You: {transcript}{overwrite_chars}")
                sys.stdout.flush()
                num_chars_printed = len(transcript)
            else:
                print(f"\r📝 You: {transcript}{overwrite_chars}")
                
                # Check for exit keywords
                if re.search(r"\b(exit|quit|stop|bye)\b", transcript, re.I):
                    print("👋 Exiting...")
                    return None
                    
                final_transcript = transcript
                num_chars_printed = 0
                
        return final_transcript
        
    def _generate_response(self, user_input: str) -> str:
        """Generate response using Gemini."""
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": user_input})
        
        # Build prompt with history
        prompt = f"{self.system_prompt}\n\n"
        for msg in self.conversation_history[-6:]:  # Last 3 turns
            role = "Patient" if msg["role"] == "user" else "CureMate"
            prompt += f"{role}: {msg['content']}\n"
        prompt += "CureMate:"
        
        # Generate response
        response = self.gemini_client.models.generate_content(
            model=self.gemini_model,
            contents=prompt
        )
        
        ai_response = response.text.strip()
        
        # Add to history
        self.conversation_history.append({"role": "assistant", "content": ai_response})
        
        return ai_response
        
    def _speak(self, text: str):
        """Convert text to speech and play it."""
        print(f"🔊 Speaking: {text[:50]}{'...' if len(text) > 50 else ''}")
        
        # Synthesize speech
        synthesis_input = texttospeech.SynthesisInput(text=text)
        voice = texttospeech.VoiceSelectionParams(
            language_code=self.tts_language_code,
            name=self.tts_voice_name,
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
        audio_data = response.audio_content
        stream = self.audio_out.open(
            format=pyaudio.paInt16,
            channels=1,
            rate=24000,
            output=True
        )
        try:
            stream.write(audio_data)
        finally:
            stream.stop_stream()
            stream.close()
            
    def run(self):
        """Run the voice chat session."""
        if not all([SPEECH_AVAILABLE, TTS_AVAILABLE, GENAI_AVAILABLE, PYAUDIO_AVAILABLE]):
            raise RuntimeError("Missing dependencies. Install: pip install pyaudio google-cloud-speech google-cloud-texttospeech google-genai")
        
        # Check for credentials
        if not os.getenv("GOOGLE_APPLICATION_CREDENTIALS"):
            print("⚠️  GOOGLE_APPLICATION_CREDENTIALS not set.")
            print("   Set it to your Google Cloud service account JSON key path.")
            print("   Or use: gcloud auth application-default login")
            return
            
        self._init_clients()
        
        print("=" * 50)
        print("🏥 CureMate Voice Chat (Hybrid Mode)")
        print("=" * 50)
        print("Speak clearly into your microphone.")
        print("Pause after speaking to let the AI respond.")
        print("Say 'exit', 'quit', or 'bye' to end the session.")
        print("=" * 50)
        
        try:
            # Initial greeting
            greeting = "Hello! I'm CureMate, your health recovery companion. How are you feeling today?"
            print(f"🤖 AI: {greeting}")
            self._speak(greeting)
            
            while True:
                # Listen for user input
                user_input = self._transcribe()
                
                if user_input is None:
                    break
                    
                if not user_input.strip():
                    continue
                    
                # Generate response
                print("🤔 Thinking...")
                response = self._generate_response(user_input)
                print(f"🤖 AI: {response}")
                
                # Speak response
                self._speak(response)
                
        except KeyboardInterrupt:
            print("\n⏹️  Stopping...")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self._close_clients()
            print("👋 Session ended.")


def main():
    """Run voice chat from terminal."""
    # Sample patient data
    patient_data = {
        "user_name": "John",
        "user_age": 45,
        "user_gender": "male",
        "conditions": ["Type 2 Diabetes", "Hypertension"],
        "allergies": ["Penicillin"],
        "symptoms": "Feeling tired and frequent urination",
        "medications": [
            {"name": "Metformin", "dosage": "500mg"},
            {"name": "Lisinopril", "dosage": "10mg"}
        ],
        "persona": "coach"
    }
    
    system_prompt = build_system_prompt(**patient_data)
    
    chat = HybridVoiceChat(system_prompt=system_prompt)
    chat.run()


if __name__ == "__main__":
    import sys
    main()
