import os
import math
import logging
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from langchain_google_genai import ChatGoogleGenerativeAI

from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

def get_gemini_llm(model_name="gemini-2.5-flash", temperature=0, structured_output=None):
    """
    Returns a ChatGoogleGenerativeAI instance using the GOOGLE_API_KEY (AI Studio).
    The AQ.* key format is accepted by the standard Generative Language API — no
    Vertex AI SDK / application-default-credentials needed.
    """
    google_api_key = config.GOOGLE_API_KEY or os.getenv("GEMINI_API_KEY")

    print(f"Using Gemini AI Studio endpoint for {model_name}...")
    llm = ChatGoogleGenerativeAI(
        model=model_name,
        temperature=temperature,
        google_api_key=google_api_key,
    )

    if structured_output:
        return llm.with_structured_output(structured_output)
    return llm


async def invoke_with_retry(llm, messages, langsmith_config=None):
    """
    Wrapper for llm.ainvoke with exponential backoff retry logic.
    Retries on transient errors like rate limits or timeouts.
    """
    
    @retry(
        stop=stop_after_attempt(config.LLM_MAX_RETRIES),
        wait=wait_exponential(
            min=config.LLM_RETRY_MIN_WAIT, 
            max=config.LLM_RETRY_MAX_WAIT
        ),
        retry=retry_if_exception_type((Exception,)), # Generic for now, can be refined per provider
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying LLM call (attempt {retry_state.attempt_number})..."
        )
    )
    async def _invoke():
        if langsmith_config:
            return await llm.ainvoke(messages, config=langsmith_config)
        return await llm.ainvoke(messages)
    
    return await _invoke()


async def call_gemini_with_logprobs(messages_content: list, model_name="gemini-2.5-flash", temperature=0, top_logprobs=5):
    """
    Calls the Gemini API directly (not via LangChain) with logprobs enabled.
    LangChain's ChatGoogleGenerativeAI does NOT expose logprobs in response_metadata
    for Vertex AI, so we use the native google-genai SDK.
    
    Args:
        messages_content: List of content parts for the API call (text + images)
        model_name: Gemini model to use
        temperature: Sampling temperature
        top_logprobs: Number of top alternative tokens to return (1-20)
    
    Returns:
        dict with:
            - text: str — the generated text response
            - logprobs_result: dict — raw logprobs data from the API
            - candidates: list — full candidates list from the API response
    """
    from google import genai
    from google.genai.types import GenerateContentConfig
    
    google_api_key = config.GOOGLE_API_KEY
    
    print(f"[Logprobs] Calling Gemini natively with response_logprobs=True, top_logprobs={top_logprobs}")
    
    if google_api_key and google_api_key.startswith("AQ."):
        # Vertex AI path
        client = genai.Client(
            vertexai=True,
            project=config.GOOGLE_PROJECT,
            location=config.GOOGLE_LOCATION
        )
    else:
        # AI Studio path
        client = genai.Client(api_key=google_api_key or os.getenv("GEMINI_API_KEY"))
    
    config = GenerateContentConfig(
        temperature=temperature,
        response_logprobs=True,
        logprobs=top_logprobs,
    )
    
    # Use the async generate_content
    response = await client.aio.models.generate_content(
        model=model_name,
        contents=messages_content,
        config=config_obj,
    )
    
    # Extract text
    text = response.text if response.text else ""
    
    # Extract logprobs from the first candidate
    logprobs_result = None
    if response.candidates and len(response.candidates) > 0:
        candidate = response.candidates[0]
        logprobs_result = getattr(candidate, 'logprobs_result', None)
    
    return {
        "text": text,
        "logprobs_result": logprobs_result,
        "candidates": response.candidates,
    }


def compute_logprobs_confidence(logprobs_result) -> dict:
    """
    Extracts token-level logprobs from a Gemini native API logprobs_result
    and computes confidence scores.
    
    Args:
        logprobs_result: The logprobs_result object from Gemini API candidate
        
    Returns:
        dict with:
            - overall_confidence: float (0.0-1.0) — average token probability
            - token_details: list of (token, probability, logprob) tuples
            - min_confidence: float — lowest single-token probability (weakest link)
            - raw_logprobs: the raw logprobs data for further analysis
    """
    if not logprobs_result:
        logger.warning("No logprobs_result provided.")
        return {
            "overall_confidence": None,
            "token_details": [],
            "min_confidence": None,
            "raw_logprobs": None,
        }
    
    token_details = []
    
    # Native Gemini SDK: logprobs_result has chosen_candidates list
    chosen = getattr(logprobs_result, 'chosen_candidates', None)
    
    if chosen:
        for candidate in chosen:
            token = getattr(candidate, 'token', '')
            logprob = getattr(candidate, 'log_probability', 0.0)
            if logprob is None:
                logprob = 0.0
            probability = math.exp(logprob)
            token_details.append((token, probability, logprob))
    
    # Fallback: try dict-based access
    if not token_details and isinstance(logprobs_result, dict):
        candidates_list = logprobs_result.get('chosen_candidates', logprobs_result.get('chosenCandidates', []))
        for candidate in candidates_list:
            if isinstance(candidate, dict):
                token = candidate.get('token', '')
                logprob = candidate.get('log_probability', candidate.get('logProbability', 0.0))
                if logprob is None:
                    logprob = 0.0
                probability = math.exp(logprob)
                token_details.append((token, probability, logprob))
    
    if not token_details:
        logger.warning("Could not extract token details from logprobs_result. Type: %s", type(logprobs_result))
        return {
            "overall_confidence": None,
            "token_details": [],
            "min_confidence": None,
            "raw_logprobs": logprobs_result,
        }
    
    # Compute aggregate scores
    probabilities = [p for _, p, _ in token_details]
    avg_logprob = sum(lp for _, _, lp in token_details) / len(token_details)
    overall_confidence = math.exp(avg_logprob)
    min_confidence = min(probabilities)
    
    return {
        "overall_confidence": round(overall_confidence, 4),
        "token_details": token_details,
        "min_confidence": round(min_confidence, 4),
        "raw_logprobs": logprobs_result,
    }


def compute_segment_confidence(token_details: list, segment_text: str) -> float:
    """
    Computes the confidence for a specific text segment (e.g., a medicine name)
    by finding the tokens that make up that segment and averaging their probabilities.
    
    Args:
        token_details: list of (token, probability, logprob) tuples from compute_logprobs_confidence
        segment_text: the text to find confidence for (e.g., "Paracetamol")
        
    Returns:
        float: confidence score (0.0-1.0) for that segment, or None if segment not found
    """
    if not token_details or not segment_text:
        return None
    
    segment_lower = segment_text.lower().strip()
    
    # Build a running concatenation of tokens and find where the segment starts
    full_text = ""
    token_positions = []  # (start_idx, end_idx, probability, logprob)
    
    for token, prob, logprob in token_details:
        start = len(full_text)
        full_text += token
        end = len(full_text)
        token_positions.append((start, end, prob, logprob))
    
    # Find the segment in the full text (case-insensitive)
    full_text_lower = full_text.lower()
    seg_start = full_text_lower.find(segment_lower)
    
    if seg_start == -1:
        # Try partial match (e.g., medicine name might be split across tokens differently)
        # Fall back to None
        return None
    
    seg_end = seg_start + len(segment_lower)
    
    # Find all tokens that overlap with this segment range
    matching_logprobs = []
    for t_start, t_end, prob, logprob in token_positions:
        # Check if token overlaps with segment
        if t_start < seg_end and t_end > seg_start:
            matching_logprobs.append(logprob)
    
    if not matching_logprobs:
        return None
    
    # Average logprob → probability
    avg_logprob = sum(matching_logprobs) / len(matching_logprobs)
    return round(math.exp(avg_logprob), 4)


async def transcribe_audio_gemini(audio_path: str) -> str:
    """
    Takes an audio file path, encodes it to base64, and uses Gemini Flash to transcribe the audio.
    Supports multi-language transcription natively.
    """
    import base64
    from langchain_core.messages import HumanMessage
    
    llm = get_gemini_llm("gemini-2.5-flash", temperature=0)
    
    # Determine mime type
    mime_type = "audio/ogg"
    if audio_path.endswith(".mp3"):
        mime_type = "audio/mpeg"
    elif audio_path.endswith(".wav"):
        mime_type = "audio/wav"
        
    with open(audio_path, "rb") as f:
        audio_data = base64.b64encode(f.read()).decode("utf-8")
        
    message = HumanMessage(
        content=[
            {
                "type": "text",
                "text": "You are a precise audio transcription AI. Please transcribe the following audio clip exactly as spoken, in the original language. Do not translate it. Only return the transcribed text, nothing else."
            },
            {
                "type": "image_url",
                "image_url": {"url": f"data:{mime_type};base64,{audio_data}"}
            }
        ]
    )
    
    response = await llm.ainvoke([message])
    
    content_out = response.content
    if isinstance(content_out, list):
        content_out = " ".join([str(c.get("text", "")) for c in content_out if isinstance(c, dict)])
        
    return str(content_out).strip()

def generate_audio_tts(text: str, output_filepath: str) -> str:
    """
    Generates audio from text using the Gemini Live API, then converts to OGG Opus
    format for WhatsApp compatibility (WAV is NOT supported by WhatsApp/Twilio).
    """
    import asyncio
    import wave
    import subprocess
    from google import genai
    from google.genai.types import LiveConnectConfig, SpeechConfig, VoiceConfig, PrebuiltVoiceConfig

    async def _generate():
        client = genai.Client(
            vertexai=True, 
            project=config.GOOGLE_PROJECT, 
            location=config.GOOGLE_LOCATION
        )
        MODEL_ID = "gemini-live-2.5-flash-native-audio"

        live_config = LiveConnectConfig(
            response_modality=["AUDIO"],
            speech_config=SpeechConfig(
                voice_config=VoiceConfig(
                    prebuilt_voice_config=PrebuiltVoiceConfig(voice_name="Aoede")
                ),
                language_code="en-IN", 
            ),
            system_instruction="You are a text-to-speech engine. Your only job is to recite the exact words provided by the user verbatim. Speak with a natural Indian English accent. Do not add any conversational filler, do not answer questions. Just repeat the text aloud."
        )

        audio_data = bytearray()
        
        async with client.aio.live.connect(model=MODEL_ID, config=live_config) as session:
            from google.genai.types import LiveClientContent, LiveClientRealtimeInput
            await session.send(input=text, end_of_turn=True)

            async for message in session.receive():
                if message.server_content and message.server_content.model_turn:
                    parts = message.server_content.model_turn.parts
                    for part in parts:
                        if part.inline_data:
                            audio_data.extend(part.inline_data.data)
                
                if message.server_content and message.server_content.turn_complete:
                    break

        # Save intermediate WAV file
        wav_path = output_filepath.rsplit(".", 1)[0] + ".wav"
            
        with wave.open(wav_path, 'wb') as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2) # 16-bit
            wav_file.setframerate(24000) # 24kHz
            wav_file.writeframes(audio_data)
        
        # Convert WAV -> OGG Opus (WhatsApp only supports OGG with opus codec via Twilio)
        ogg_path = output_filepath.rsplit(".", 1)[0] + ".ogg"
        try:
            import imageio_ffmpeg
            ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
            
            result = subprocess.run([
                ffmpeg_exe, "-y",        # Overwrite output
                "-i", wav_path,          # Input WAV
                "-c:a", "libopus",       # Opus codec (required by WhatsApp)
                "-b:a", "64k",           # Bitrate
                "-ar", "48000",          # Opus requires 48kHz
                ogg_path                 # Output OGG
            ], capture_output=True, text=True, timeout=30)
            
            if result.returncode == 0:
                # Clean up intermediate WAV
                import os
                os.remove(wav_path)
                print(f"Audio converted to OGG Opus: {ogg_path}")
                return ogg_path
            else:
                print(f"ffmpeg conversion failed: {result.stderr[:200]}")
                print("Falling back to WAV (may not deliver on WhatsApp)")
                return wav_path
                
        except Exception as e:
            print(f"OGG conversion error: {e}. Falling back to WAV.")
            return wav_path

    # Run the async generation
    new_filepath = asyncio.run(_generate())
    return new_filepath
