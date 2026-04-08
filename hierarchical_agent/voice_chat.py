"""
Gemini Live Voice Chat - Terminal-based real-time voice conversation.

Uses Google Gemini Live API for bidirectional audio streaming.
Integrates with hierarchical_agent context for personalized responses.
"""

import os
import asyncio
import base64
import numpy as np
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# Audio constants (matching web reference)
SEND_RATE = 16000      # Sample rate Gemini expects
RECEIVE_RATE = 24000   # AI audio output sample rate
CHANNELS = 1
SAMPLE_WIDTH = 2       # 16-bit

# Model for Live API
MODEL = "gemini-2.5-flash-native-audio-preview-12-2025"  # Live API model for bidirectional voice
VOICE = "Zephyr"

# Try to import audio libraries
try:
    import pyaudio
    PYAUDIO_AVAILABLE = True
except ImportError:
    PYAUDIO_AVAILABLE = False
    print("⚠️  pyaudio not installed. Run: pip install pyaudio")

# Try to import Google GenAI
try:
    from google import genai
    from google.genai import types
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
    
    parts.append("Keep responses short and conversational. Always recommend emergency services for life-threatening situations.")
    
    return " ".join(parts)


def float32_to_int16(float32_bytes: bytes) -> bytes:
    """Convert float32 PCM to int16 PCM."""
    import numpy as np
    float32_array = np.frombuffer(float32_bytes, dtype=np.float32)
    int16_array = (float32_array * 32767).clip(-32768, 32767).astype(np.int16)
    return int16_array.tobytes()


def int16_to_float32(int16_bytes: bytes) -> bytes:
    """Convert int16 PCM to float32 PCM."""
    import numpy as np
    int16_array = np.frombuffer(int16_bytes, dtype=np.int16)
    float32_array = int16_array.astype(np.float32) / 32768.0
    return float32_array.tobytes()


def resample_audio(input_data: bytes, input_rate: int, output_rate: int) -> bytes:
    """Resample audio data using linear interpolation."""
    import numpy as np
    from scipy import signal
    
    if input_rate == output_rate:
        return input_data
    
    # Convert bytes to numpy array
    audio = np.frombuffer(input_data, dtype=np.int16)
    
    # Calculate number of output samples
    num_samples = int(len(audio) * output_rate / input_rate)
    
    # Resample
    resampled = signal.resample(audio, num_samples)
    
    # Convert back to int16
    return resampled.astype(np.int16).tobytes()


class VoiceChat:
    """Terminal-based Gemini Live Voice Chat."""
    
    def __init__(
        self,
        api_key: str = None,
        system_prompt: str = None,
        model: str = MODEL,
        voice: str = VOICE,
        input_device_index: int = None
    ):
        self.api_key = api_key or os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_CLOUD_API_KEY")
        self.system_prompt = system_prompt or build_system_prompt()
        self.model = model
        self.voice = voice
        self.input_device_index = input_device_index
        
        # Audio
        self.audio_in = None
        self.audio_out = None
        self.is_running = False
        self.is_muted = False
        
        # Session
        self.session = None
        self.client = None
        
    def _init_audio(self):
        """Initialize PyAudio."""
        if not PYAUDIO_AVAILABLE:
            raise RuntimeError("pyaudio not installed. Run: pip install pyaudio")
        
        self.audio_in = pyaudio.PyAudio()
        self.audio_out = pyaudio.PyAudio()
        
    def _close_audio(self):
        """Close audio streams."""
        if self.audio_in:
            self.audio_in.terminate()
        if self.audio_out:
            self.audio_out.terminate()
            
    async def _play_audio(self, pcm_data: bytes, sample_rate: int = RECEIVE_RATE):
        """Play PCM audio through speakers (non-blocking)."""
        loop = asyncio.get_event_loop()
        
        def _sync_play():
            stream = self.audio_out.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=sample_rate,
                output=True
            )
            try:
                stream.write(pcm_data)
            finally:
                stream.stop_stream()
                stream.close()
        
        await loop.run_in_executor(None, _sync_play)
            
    async def run(self):
        """Run the voice chat session."""
        if not GENAI_AVAILABLE:
            raise RuntimeError("google-genai not installed. Run: pip install google-genai")
        
        if not self.api_key:
            raise ValueError("API key required. Set GOOGLE_API_KEY environment variable.")
        
        self._init_audio()
        self.is_running = True
        
        # Create client
        self.client = genai.Client(api_key=self.api_key)
        
        # Configure session with VAD settings
        config = types.LiveConnectConfig(
            response_modalities=["AUDIO"],
            system_instruction={"parts": [{"text": self.system_prompt}]},
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=self.voice
                    )
                )
            ),
            # Enable automatic VAD with proper settings
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False,
                )
            )
        )
        
        print(f"🔌 Connecting to Gemini Live ({self.model})...")
        
        try:
            # Use async context manager for live connection
            async with self.client.aio.live.connect(model=self.model, config=config) as session:
                print("✅ Connected! Start speaking...")
                print("─" * 50)
                
                async with asyncio.TaskGroup() as tg:
                    # Task 1: Send audio to Gemini
                    tg.create_task(self._send_audio_loop(session))
                    
                    # Task 2: Receive audio from Gemini
                    tg.create_task(self._receive_audio_loop(session))
                    
        except KeyboardInterrupt:
            print("\n⏹️  Stopping...")
        except Exception as e:
            print(f"❌ Error: {e}")
            import traceback
            traceback.print_exc()
        finally:
            self.is_running = False
            self._close_audio()
            print("👋 Session ended.")
        
    async def _audio_input_generator(self):
        """Capture audio from microphone and yield PCM chunks."""
        try:
            stream = self.audio_in.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SEND_RATE,
                input=True,
                input_device_index=self.input_device_index,
                frames_per_buffer=4096
            )
        except OSError as e:
            print(f"\n❌ Cannot open microphone device {self.input_device_index}: {e}")
            print("Trying default device...")
            stream = self.audio_in.open(
                format=pyaudio.paInt16,
                channels=CHANNELS,
                rate=SEND_RATE,
                input=True,
                frames_per_buffer=4096
            )
        
        print("🎤 Listening... (Speak clearly, pause when done)")
        
        try:
            while self.is_running and not self.is_muted:
                data = stream.read(4096, exception_on_overflow=False)
                yield data
                await asyncio.sleep(0.01)
        finally:
            stream.stop_stream()
            stream.close()
            
    async def _send_audio_loop(self, session):
        """Continuously capture and send audio to Gemini with silence detection."""
        chunk_count = 0
        silence_chunks = 0
        silence_threshold = 50  # RMS below this = silence
        speech_threshold = 100  # RMS above this = definitely speaking
        silence_limit = 20  # Number of silent chunks to trigger response (2 sec)
        was_speaking = False
        speech_detected = False  # Only trigger after actual speech
        
        async for chunk in self._audio_input_generator():
            if not self.is_running:
                break
            
            # Calculate RMS for this chunk
            samples = np.frombuffer(chunk, dtype=np.int16)
            rms = np.sqrt(np.mean(samples.astype(np.float32) ** 2))
            
            # Detect speech vs silence
            if rms > speech_threshold:
                # Definitely speaking
                silence_chunks = 0
                was_speaking = True
                speech_detected = True
            elif rms > silence_threshold:
                # Possible speech, reset silence counter
                silence_chunks = 0
            elif was_speaking:
                # Silence after speech
                silence_chunks += 1
            
            # Send raw PCM audio bytes to Gemini
            try:
                await session.send_realtime_input(
                    audio=types.Blob(
                        data=chunk,
                        mime_type="audio/pcm;rate=16000"
                    )
                )
                chunk_count += 1
                
                # Show audio level every 10 chunks
                if chunk_count % 10 == 0:
                    bars = min(int(rms / 100), 20)
                    status = "🔊" if rms > speech_threshold else ("🔇" if silence_chunks > 0 else "⏳")
                    print(f"\r🎤 Level: {'█' * bars}{'░' * (20 - bars)}| RMS:{int(rms):5d} {status}", end="", flush=True)
                
                # Only trigger response after actual speech detected
                if speech_detected and was_speaking and silence_chunks >= silence_limit:
                    print(f"\n\n⏸️  Silence detected after speech, triggering response...")
                    await session.send_realtime_input(audio_stream_end=True)
                    was_speaking = False
                    speech_detected = False
                    silence_chunks = 0
                    
            except Exception as e:
                print(f"\nSend error: {e}")
                break
        print()  # Newline after loop
                
    async def _receive_audio_loop(self, session):
        """Continuously receive and play audio from Gemini."""
        audio_buffer = []  # Buffer to collect audio chunks
        
        async for message in session.receive():
            if not self.is_running:
                break
            
            # Debug: show message type
            print(f"\n📦 Received message type: {type(message).__name__}")
            
            # Handle server content
            if message.server_content:
                parts = None
                if message.server_content.model_turn:
                    parts = message.server_content.model_turn.parts
                
                if parts:
                    for part in parts:
                        # Audio response - check for inline_data or audio_data
                        if hasattr(part, 'inline_data') and part.inline_data:
                            audio_data = part.inline_data.data
                            if audio_data:
                                audio_buffer.append(audio_data)
                        elif hasattr(part, 'audio_data') and part.audio_data:
                            audio_buffer.append(part.audio_data)
                        
                        # Text transcript
                        if hasattr(part, 'text') and part.text:
                            print(f"📝 AI: {part.text}")
                
                # Turn complete - play buffered audio
                if message.server_content.turn_complete:
                    if audio_buffer:
                        full_audio = b''.join(audio_buffer)
                        print(f"🔊 Playing audio ({len(full_audio)} bytes)...")
                        await self._play_audio(full_audio, RECEIVE_RATE)
                        audio_buffer.clear()
                    print("🎯 Turn complete")
                
                # Handle interruption
                if hasattr(message.server_content, 'interrupted') and message.server_content.interrupted:
                    print("⚠️ Interrupted")
                    audio_buffer.clear()
                    
            # Handle errors
            if hasattr(message, 'error') and message.error:
                print(f"❌ API Error: {message.error}")
                break


async def main():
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
    
    # List available input devices
    print("\n📋 Available Microphones:")
    print("=" * 50)
    p = pyaudio.PyAudio()
    input_devices = []
    default_device = None
    for i in range(p.get_device_count()):
        info = p.get_device_info_by_index(i)
        if info['maxInputChannels'] > 0:
            input_devices.append((i, info['name'], info['defaultSampleRate']))
            # Mark default device
            try:
                if p.get_default_input_device_info()['index'] == i:
                    default_device = i
                    print(f"🎤 [{i}] {info['name']} (DEFAULT) 🎯")
                else:
                    print(f"🎤 [{i}] {info['name']}")
            except:
                print(f"🎤 [{i}] {info['name']}")
    p.terminate()
    print("=" * 50)
    
    # Select device
    device_index = None
    try:
        choice = input(f"\nSelect microphone number (press Enter for default [{default_device}]): ").strip()
        if choice:
            device_index = int(choice)
    except (ValueError, EOFError):
        pass
    
    print("\n" + "=" * 50)
    print("💡 TIPS:")
    print("   - Speak CLEARLY and LOUDLY into microphone")
    print("   - PAUSE for 1-2 seconds after speaking")
    print("   - Watch the RMS level - it should go up when you speak")
    print("=" * 50 + "\n")
    
    chat = VoiceChat(system_prompt=system_prompt, input_device_index=device_index)
    await chat.run()


if __name__ == "__main__":
    asyncio.run(main())
