import os
import re
import requests
import json
import uuid
from google.cloud import storage
from medical_ai_agent.database import init_db_pool, close_db_pool, get_db_connection
from datetime import date
from typing import Optional, List, Dict
from fastapi import FastAPI, Form, Request, BackgroundTasks
from fastapi.responses import PlainTextResponse
from fastapi.staticfiles import StaticFiles
from medical_ai_agent.config import config
from medical_ai_agent.translation import detect_language, translate_inbound, translate_outbound
from medical_ai_agent.voice import transcribe_audio, generate_sarvam_tts
from twilio.rest import Client

# --- CRITICAL WINDOWS ENCODING FIX ---
# Force Windows terminals (cp1252) to accept UTF-8 to prevent emoji crash bounds
import sys
if sys.platform == "win32":
    import codecs
    try:
        if hasattr(sys.stdout, 'buffer'):
            sys.stdout = codecs.getwriter("utf-8")(sys.stdout.buffer, 'strict')
        if hasattr(sys.stderr, 'buffer'):
            sys.stderr = codecs.getwriter("utf-8")(sys.stderr.buffer, 'strict')
    except Exception as e:
        print(f"Skipping custom stdout encoding wrapper: {e}")
# LangSmith Tracing — set explicitly to ensure they're available
if config.LANGSMITH_API_KEY:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    os.environ["LANGCHAIN_API_KEY"] = config.LANGSMITH_API_KEY
    os.environ["LANGCHAIN_PROJECT"] = config.LANGSMITH_PROJECT
    print("LangSmith tracing ENABLED - project:", os.environ["LANGCHAIN_PROJECT"])
else:
    print("LangSmith tracing DISABLED - no LANGSMITH_API_KEY found")

# Import the core LangGraph logic (AFTER env vars are set)
from medical_ai_agent.graph import build_graph

app = FastAPI(title="Medical AI Agent - WhatsApp Webhook")

# Twilio Client Setup
TWILIO_ACCOUNT_SID = config.TWILIO_ACCOUNT_SID
TWILIO_AUTH_TOKEN = config.TWILIO_AUTH_TOKEN
TWILIO_PHONE_NUMBER = config.TWILIO_PHONE_NUMBER

PG_URI = config.PG_URI

# Use upload directory from config
UPLOAD_DIR = config.UPLOAD_DIR

# Mount the uploads directory to serve media files back to Twilio over the internet
app.mount("/audio", StaticFiles(directory=UPLOAD_DIR), name="audio")

# Build graph once at startup
agent_graph = build_graph()

# ============================================================
# DIRECT CHAT ENDPOINT (no WhatsApp / Twilio needed)
# ============================================================
from pydantic import BaseModel as PydanticBaseModel

class ChatRequest(PydanticBaseModel):
    message: str
    patient_id: str = "test-user-001"

@app.post("/chat")
async def direct_chat(req: ChatRequest):
    """
    Test the graph directly without WhatsApp.
    
    Usage (curl):
      curl -X POST http://localhost:8000/chat \
        -H "Content-Type: application/json" \
        -d '{"message": "Hello Nani!", "patient_id": "test-user-001"}'
    
    Usage (browser): Go to http://localhost:8000/docs and use the Swagger UI.
    """
    initial_state = {
        "image_path": None,
        "food_image_path": None,
        "patient_id": req.patient_id,
        "session_id": "test-session",
        "user_input": req.message,
        "chat_history": [{"role": "user", "content": req.message}],
        "persona_type": "Companion",
        "engagement_score": 50,
        "research_iteration_count": 0,
        "long_term_memories": "",
        "sentiment": "neutral",
        "errors": [],
    }
    
    try:
        # LangSmith config — labels each trace for the dashboard
        langsmith_config = {
            "run_name": "SisterNani – Direct Chat",
            "tags": ["direct-test", f"patient:{req.patient_id}"],
            "metadata": {"source": "api", "patient_id": req.patient_id},
            "configurable": {"thread_id": f"direct-{req.patient_id}"},
        }
        result = await agent_graph.ainvoke(initial_state, config=langsmith_config)
        return {
            "triage_level": result.get("triage_level"),
            "triage_reason": result.get("triage_reason"),
            "final_message": result.get("final_message", "No response generated."),
            "needs_human_review": result.get("needs_human_review", False),
            "errors": result.get("errors", []),
        }
    except Exception as e:
        return {"error": str(e), "triage_level": None, "final_message": None}

# Start proactive medication & health scheduler
proactive_scheduler = None

@app.on_event("startup")
async def startup_event():
    global proactive_scheduler
    try:
        await init_db_pool()
        from medical_ai_agent.scheduler import start_scheduler
        proactive_scheduler = start_scheduler()
    except Exception as e:
        print(f"Scheduler startup failed: {e}. Proactive reminders disabled.")

@app.on_event("shutdown")
async def shutdown_event():
    global proactive_scheduler
    await close_db_pool()
    if proactive_scheduler:
        proactive_scheduler.shutdown()
        print("Proactive scheduler stopped.")

def normalize_phone(phone: str) -> str:
    """Strips all non-numeric characters and ensures a leading '+' is present."""
    phone = str(phone).strip()
    if not phone:
        return ""
        
    # Skip formatting for special local development usernames
    if phone.startswith("web_user") or phone.startswith("ws_test"):
        return phone
        
    numeric_part = "".join(filter(str.isdigit, phone))
    return f"+{numeric_part}" if numeric_part else phone

async def get_or_create_user(whatsapp_number: str) -> tuple[str, int, str, str]:
    """Finds a user by WhatsApp number, or creates a new one and returns the profile data."""
    whatsapp_number = normalize_phone(whatsapp_number)
    async with get_db_connection() as conn:
        row = await conn.fetchrow("SELECT user_id, onboarding_step, persona_type, first_name FROM users WHERE whatsapp_number = $1", whatsapp_number)
        if row:
            return str(row['user_id']), row['onboarding_step'], row['persona_type'], row['first_name'] or ""
            
        user_id = str(uuid.uuid4())
        await conn.execute(
            "INSERT INTO users (user_id, whatsapp_number, onboarding_step, persona_type) VALUES ($1, $2, 1, 'Coach')",
            user_id, whatsapp_number
        )
        return user_id, 1, "Coach", ""

async def update_user_step(user_id: str, step: int):
    async with get_db_connection() as conn:
        await conn.execute("UPDATE users SET onboarding_step = $1 WHERE user_id = $2", step, user_id)

async def get_user_state(user_id: str) -> tuple[int, bool]:
    async with get_db_connection() as conn:
        row = await conn.fetchrow("SELECT engagement_score, negative_sentiment_flag FROM users WHERE user_id = $1", user_id)
        return row['engagement_score'] if row else 50, row['negative_sentiment_flag'] if row else False

async def set_negative_sentiment(user_id: str, is_negative: bool):
    async with get_db_connection() as conn:
        await conn.execute("UPDATE users SET negative_sentiment_flag = $1 WHERE user_id = $2", is_negative, user_id)

async def update_user_name(user_id: str, name: str):
    async with get_db_connection() as conn:
        await conn.execute("UPDATE users SET first_name = $1 WHERE user_id = $2", name, user_id)

async def update_user_demographics(user_id: str, age: int, gender: str, persona_type: str):
    async with get_db_connection() as conn:
        await conn.execute("UPDATE users SET age = $1, gender = $2, persona_type = $3 WHERE user_id = $4", age, gender, persona_type, user_id)

async def add_engagement_points(user_id: str, points: int):
    async with get_db_connection() as conn:
        await conn.execute("UPDATE users SET engagement_score = engagement_score + $1 WHERE user_id = $2", points, user_id)

def get_session_id(user_id: str) -> str:
    """Generates a session ID based on the current date, effectively grouping 24h chats."""
    # A simple daily session id for MVP
    return f"{user_id}_{date.today().isoformat()}"

async def log_message(user_id: str, session_id: str, role: str, content: str, media_url: Optional[str] = None):
    """Writes a message to the episodic chat_history table."""
    message_id = str(uuid.uuid4())
    # Defensive: ensure content is always a string
    if isinstance(content, list):
        content = " ".join([str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in content])
    content = str(content)
    token_count = len(content.split()) # Naive token count for tracking
    
    async with get_db_connection() as conn:
        await conn.execute(
            '''INSERT INTO chat_history 
               (message_id, user_id, session_id, role, content, media_url, token_count) 
               VALUES ($1, $2, $3, $4, $5, $6, $7)''',
            message_id, user_id, session_id, role, content, media_url, token_count
        )

async def get_chat_history(session_id: str, limit: int = 10) -> List[Dict[str, str]]:
    """Retrieves the last N messages for the active session, ordered correctly."""
    async with get_db_connection() as conn:
        rows = await conn.fetch(
            '''SELECT role, content FROM chat_history 
               WHERE session_id = $1 
               ORDER BY created_at DESC LIMIT $2''',
            session_id, limit
        )
    
    # Reverse to chronological order
    history = []
    for row in reversed(rows):
        history.append({"role": row['role'], "content": row['content']})
    return history

async def get_chat_history_by_user(user_id: str, limit: int = 50) -> List[Dict[str, str]]:
    """Retrieves the last N messages for the user across ALL sessions."""
    async with get_db_connection() as conn:
        rows = await conn.fetch(
            '''SELECT role, content FROM chat_history 
               WHERE user_id = $1 
               ORDER BY created_at DESC LIMIT $2''',
            user_id, limit
        )
    
    # Reverse to chronological order
    history = []
    for row in reversed(rows):
        history.append({"role": row['role'], "content": row['content']})
    return history


def download_twilio_media(media_url: str, filename: str) -> str:
    """Downloads an image sent via WhatsApp through Twilio."""
    # Twilio media URLs require HTTP Basic Auth with Account SID and Auth Token
    response = requests.get(media_url, auth=(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN))
    if response.status_code == 200:
        filepath = os.path.join(UPLOAD_DIR, filename)
        with open(filepath, 'wb') as f:
            f.write(response.content)
        return filepath
    else:
        raise Exception(f"Failed to download media: {response.status_code} - {response.text}")

def upload_audio_to_gcs(local_file_path: str, filename: str) -> str:
    """Uploads a generated audio file to Google Cloud Storage and returns the public URL."""
    # NOTE: Set your actual GCP Project ID bucket name here
    bucket_name = "curemate-audio-uploads-fluted-gantry"
    storage_client = storage.Client()
    bucket = storage_client.bucket(bucket_name)
    blob = bucket.blob(f"tts_outputs/{filename}")
    
    # Upload the .ogg file
    blob.upload_from_filename(local_file_path)
    
    # Return the public URL for the frontend/WhatsApp to play
    return blob.public_url

def send_whatsapp_message(to_number: str, body: str, media_url: Optional[str] = None):
    """Sends a text message back to the patient via WhatsApp, chunking if too long, and attaching media if present."""
    if not all([TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN, TWILIO_PHONE_NUMBER]):
        print("WARNING: Twilio credentials missing in .env. Skipping real SMS.")
        print(f"Would have sent to {to_number}: {body}")
        if media_url: print(f"With Media URL: {media_url}")
        return

    # Skip Twilio for the web UI test user
    if "web_user" in to_number:
        print(f"📡 [WEB UI] Sent to web_user: {str(body)[:100]}...")
        return

    client = Client(TWILIO_ACCOUNT_SID, TWILIO_AUTH_TOKEN)
    
    # Ensure both numbers have the 'whatsapp:' prefix
    from_number = TWILIO_PHONE_NUMBER
    if not from_number.startswith("whatsapp:"):
        from_number = f"whatsapp:{from_number}"
        
    if not to_number.startswith("whatsapp:"):
        to_number = f"whatsapp:{to_number}"

    print(f"[DEBUG] Sending WhatsApp to: {to_number}")
    print(f"[DEBUG] Message body (first 200 chars): {str(body)[:200]}")
    print(f"[DEBUG] Media URL: {media_url}")

    # Twilio has a 1600 character limit for WhatsApp messages.
    # We chunk the message to 1500 characters to be safe.
    chunk_size = 1500
    chunks = [body[i:i+chunk_size] for i in range(0, len(body), chunk_size)]
    
    # Step 1: Send TEXT chunks first (without media) to ensure delivery
    for i, chunk in enumerate(chunks):
        if len(chunks) > 1:
            chunk = f"[{i+1}/{len(chunks)}]\n{chunk}"
            
        kwargs = {
            "body": chunk,
            "from_": from_number,
            "to": to_number
        }
            
        try:
            message = client.messages.create(**kwargs)
            print(f"Twilio message sent. SID: {message.sid}")
        except Exception as e:
            print(f"Twilio text message send failed (non-critical for Web UI): {e}")
    
    # Step 2: Send audio as a SEPARATE media-only message (ngrok free URLs can block MMS delivery)
    if media_url:
        try:
            media_msg = client.messages.create(
                body="🔊 Voice Note from Sister Nani",
                from_=from_number,
                to=to_number,
                media_url=[media_url]
            )
            print(f"Twilio audio message sent. SID: {media_msg.sid}")
        except Exception as e:
            print(f"Audio message send failed (non-critical): {e}")

async def process_patient_request(sender: str, body: str, image_path: Optional[str] = None, base_url: str = "", return_state_only: bool = False, media_url: Optional[str] = None, content_type: Optional[str] = None):
    """Background task to run the LangGraph workflow and respond."""
    print(f"\n--- Processing New Patient Request from {sender} ---")

    # --- ASYNC MEDIA DOWNLOAD & TRANSCRIPTION ---
    # Moved from the webhook route so Twilio doesn't timeout!
    if media_url and content_type:
        if content_type.startswith("image/"):
            file_extension = content_type.split("/")[-1]
            if file_extension == "jpeg": file_extension = "jpg"
            filename = f"whatsapp_{uuid.uuid4().hex[:8]}.{file_extension}"
            try:
                image_path = download_twilio_media(media_url, filename)
            except Exception as e:
                print(f"Error downloading image: {e}")
        elif content_type.startswith("audio/"):
            file_extension = "ogg"
            if "mp3" in content_type or "mpeg" in content_type: file_extension = "mp3"
            elif "wav" in content_type: file_extension = "wav"
            filename = f"whatsapp_voice_{uuid.uuid4().hex[:8]}.{file_extension}"
            try:
                audio_path = download_twilio_media(media_url, filename)
                print(f"Downloaded audio to {audio_path}. Transcribing...")
                from medical_ai_agent.llm_utils import transcribe_audio_gemini
                transcription = transcribe_audio_gemini(audio_path)
                if transcription:
                    print(f"✅ Audio Transcription successful: '{transcription}'")
                    body = transcription # Overwrite body with voice transcription
            except Exception as e:
                print(f"❌ Error processing audio: {e}")
    
    # 1. Resolve User & State
    user_id, onboarding_step, persona_type, first_name = await get_or_create_user(sender)
    session_id = get_session_id(user_id)
    
    # Always log the user input
    await log_message(user_id, session_id, "user", body, media_url=image_path)
    
    # --- BABLE FISH LAYER: Language Detection & Inbound Translation ---
    from medical_ai_agent.translation import detect_language, translate_inbound, translate_outbound
    user_language_code = await detect_language(body)
    
    if user_language_code != "en-IN":
        print(f"[Language Router] Detected {user_language_code}. Translating '{body[:20]}...' to English.")
        body_english = await translate_inbound(body, user_language_code)
    else:
        body_english = body

    # Helper to translate outbound replies for onboarding/early returns
    async def prepare_reply(text):
        if user_language_code != "en-IN":
            return await translate_outbound(text, user_language_code)
        return text

    # --- PHASE 5: THE ENGAGEMENT ENGINE (STATE MACHINE) ---
    if onboarding_step == 1:
        # Step 1: The Warm Welcome & Disclaimer
        reply = "Namaste! 🙏 I am Sister Nani, your smart health companion. I am here to help you understand your doctor's prescriptions and keep you safe from medicine mix-ups.\n\n*Please note: Nani is an AI assistant, not a replacement for your actual doctor. In emergencies, always visit a hospital.* 🏥\n\nTo get started, what should Nani call you? (Please type your First Name)"
        reply = await prepare_reply(reply)
        send_whatsapp_message(sender, reply)
        await log_message(user_id, session_id, "assistant", reply)
        await update_user_step(user_id, 2)
        return reply
        
    elif onboarding_step == 2:
        # Step 2: Critical Demographics
        # Extract name (assume first word)
        extracted_name = body.strip().split()[0].capitalize()
        await update_user_name(user_id, extracted_name)
        
        reply = f"Nice to meet you, {extracted_name} beta! 😊\n\nSo Nani can give you the correct advice, please tell me your *Age* and *Gender* (e.g., Type '45 Male' or '60 Female')."
        reply = await prepare_reply(reply)
        send_whatsapp_message(sender, reply)
        await log_message(user_id, session_id, "assistant", reply)
        await update_user_step(user_id, 3)
        return reply
        
    elif onboarding_step == 3:
        # Step 3: Parse Demographics & Fork Persona
        age_match = re.search(r'\d+', body)
        age = int(age_match.group()) if age_match else 30 # Default if failed
        gender = "Female" if "fem" in body.lower() else ("Male" if "mal" in body.lower() or "m" in body.lower().split() else "Other")
        
        # The Persona Fork
        new_persona = "Coach" if age < 50 else "Companion"
        await update_user_demographics(user_id, age, gender, new_persona)
        await add_engagement_points(user_id, 10) # Reward for providing age
        
        # Step 3 & 4: Medical History Prompt (Dynamic Routing)
        if new_persona == "Coach":
            reply = f"Got it, {first_name or 'beta'}! Let's quickly build your health profile so I can tailor my advice.\n\nPlease type in any daily health conditions (like BP or Sugar) and current medicines or allergies. It takes 10 seconds! ⏱️"
        else:
            reply = f"Thank you, beta. Now, let's make sure my advice is perfectly safe for your body. Do you have any daily health issues like Sugar (Diabetes) or High BP?\n\nYou don't have to type! Just press the microphone button 🎤 and tell me your diseases, and the names of any daily medicines you take."
            
        reply = await prepare_reply(reply)
        send_whatsapp_message(sender, reply)
        await log_message(user_id, session_id, "assistant", reply)
        await update_user_step(user_id, 4)
        return reply
        
    elif onboarding_step == 4:
        # Step 4: User provides their medical history/conditions.
        # Save it to medical_profiles and check if they have an urgent medical query.
        await add_engagement_points(user_id, 10)
        
        # Save the user's reported conditions to medical_profiles
        try:
            async with get_db_connection() as conn:
                # Check if profile exists
                existing = await conn.fetchrow(
                    "SELECT profile_id FROM medical_profiles WHERE user_id = $1", user_id
                )
                if existing:
                    await conn.execute(
                        "UPDATE medical_profiles SET chronic_conditions = $1, updated_at = NOW() WHERE user_id = $2",
                        json.dumps([body_english.strip()]), user_id
                    )
                else:
                    await conn.execute(
                        "INSERT INTO medical_profiles (user_id, chronic_conditions) VALUES ($1, $2)",
                        user_id, json.dumps([body_english.strip()])
                    )
            print(f"[Onboarding] Saved medical conditions for {user_id}: '{body[:50]}...'")
        except Exception as e:
            print(f"[Onboarding] Failed to save medical conditions: {e}")
        
        # URGENT MEDICAL QUERY DETECTION:
        # If the user is reporting an active symptom/emergency instead of just listing chronic conditions,
        # fast-track them out of onboarding and into the graph so they get real help.
        import re as _re_onboard
        _URGENT_PATTERN = _re_onboard.compile(
            r"(fever|pain|hurt|bleeding|vomit|breathless|dizzy|faint|chest\s*pain|"
            r"can'?t\s*breathe|emergency|help\s*me|please\s*help|headache|burning|"
            r"swelling|accident|injury|unconscious|seizure|rash|infection|diarr|"
            r"nausea|weakness|numbness|medication|medicine|tablet|dose)",
            _re_onboard.IGNORECASE,
        )
        if _URGENT_PATTERN.search(body_english):
            # User has an active medical concern — complete onboarding and process via graph
            print(f"[Onboarding] URGENT medical query detected during step 4: '{body[:60]}'. Fast-tracking to graph.")
            await update_user_step(user_id, 7)  # Complete onboarding
            # Fall through to the main graph processing below (don't return)
        else:
            # Normal onboarding: ask for prescription photo next
            reply = "Got it! Now, what specific disease or health issue are you taking this medicine for? (e.g., Fever, Diabetes, Ear Pain)"
            reply = await prepare_reply(reply)
            send_whatsapp_message(sender, reply)
            await log_message(user_id, session_id, "assistant", reply)
            await update_user_step(user_id, 5)
            return reply

    elif onboarding_step == 5:
        # Step 5: Ask for Prescription Image (or detect urgent medical query)
        await add_engagement_points(user_id, 10)
        
        # URGENT MEDICAL QUERY DETECTION — same as step 4
        import re as _re_onboard5
        _URGENT_PATTERN_5 = _re_onboard5.compile(
            r"(fever|pain|hurt|bleeding|vomit|breathless|dizzy|faint|chest\s*pain|"
            r"can'?t\s*breathe|emergency|help\s*me|please\s*help|headache|burning|"
            r"swelling|accident|injury|unconscious|seizure|rash|infection|diarr|"
            r"nausea|weakness|numbness|medication|medicine|tablet|dose)",
            _re_onboard5.IGNORECASE,
        )
        if _URGENT_PATTERN_5.search(body_english):
            print(f"[Onboarding] URGENT medical query detected during step 5: '{body[:60]}'. Fast-tracking to graph.")
            await update_user_step(user_id, 7)  # Complete onboarding
            # Fall through to the main graph processing below
        else:
            if persona_type == "Coach":
                reply = "Almost done! 🔒\n\nNow, click a clear photo of your doctor's prescription and send it here."
            else:
                reply = "Thank you, beta. 😌\n\nNow, please take a clear photo of the prescription paper your doctor gave you and send it to me."
                
            reply = await prepare_reply(reply)
            send_whatsapp_message(sender, reply)
            await log_message(user_id, session_id, "assistant", reply)
            await update_user_step(user_id, 6)
            return reply
        
    # --- END ONBOARDING STATE MACHINE ---
    
    # --- PRESCRIPTION CORRECTION HANDLER ---
    # Detects replies like "2 Metformin" or "1 Paracetamol, 3 Allegra"
    # and updates the stored prescription without running the full pipeline
    correction_handled, correction_reply = await _handle_prescription_correction_with_reply(user_id, sender, body)
    
    if correction_handled:
        correction_reply = await prepare_reply(correction_reply)
        await log_message(user_id, session_id, "assistant", correction_reply)
        return correction_reply

    # Check if user has an unverified prescription
    prescription_confirmed = True
    try:
        async with get_db_connection() as conn:
            res = await conn.fetchrow(
                "SELECT is_verified, extracted_json FROM prescriptions WHERE user_id = $1 ORDER BY created_at DESC LIMIT 1",
                user_id
            )
            if res:
                prescription_confirmed = res['is_verified']
                last_presc_json = res['extracted_json']
    except Exception as e:
        print(f"Error checking verification status: {e}")

    # Define verification flag
    body_clean = body.strip().lower()
    is_confirm = body_clean == "verified"

    # --- BLOCKING GATE: UNVERIFIED PRESCRIPTION ---
    # We check if there's an unverified prescription for this user.
    # If found, we ONLY allow the 'Verified' keyword or a correction.
    if not prescription_confirmed:
        if is_confirm or correction_handled:
            print(f"[Gate] Patient {user_id} passed verification gate or made a correction.")
        else:
            print(f"[Blocker] Patient {user_id} tried to proceed with '{body}' without verification.")
            try:
                import json
                if isinstance(last_presc_json, str):
                    last_presc_json = json.loads(last_presc_json)

                if last_presc_json:
                    from medical_ai_agent.models import PrescriptionExtraction
                    from medical_ai_agent.nodes.ingestion import _format_prescription_message
                    
                    # Reconstruct for re-prompt
                    for m in last_presc_json.get("medicines", []):
                        if "ocr_confidence" not in m: m["ocr_confidence"] = 0.9
                    presc_obj = PrescriptionExtraction(**last_presc_json)
                    
                    mock_state = {"patient_id": user_id, "ocr_confidence": 0.85}
                    re_prompt = "⚠️ Nani needs you to strictly type *'Verified'* if these details are correct so I can analyze them safely! 🙏\n\n"
                    re_prompt += _format_prescription_message(mock_state, presc_obj, first_name)
                    
                    send_whatsapp_message(sender, re_prompt)
                    await log_message(user_id, session_id, "assistant", re_prompt)
                    return re_prompt
            except Exception as e:
                print(f"Error in re-prompting: {e}")
            
            # Fallback block message if reconstruction fails
            generic_block = "⚠️ Please type *'Verified'* to confirm your prescription details before we proceed."
            send_whatsapp_message(sender, generic_block)
            await log_message(user_id, session_id, "assistant", generic_block)
            return generic_block

    # --- PHASE 10: BUDGET VECTOR SENTIMENT & BEHAVIORAL TRIGGERS ---
    # LATENCY FIX: Skip expensive LLM sentiment call for short/simple messages (greetings, thanks, confirmations).
    # These never carry negative sentiment worth tracking and save ~1-3s per L1 message.
    import re as _re
    _GREETING_PATTERN = _re.compile(
        r"^(h(i|ello|ey|ola)|namaste|namaskar|ok|yes|no|got it|sure|thanks?|thank\s*you|good\s*(morning|evening|night|afternoon)|bye|hm+|ya|yep|nope|haan|nahi|theek|accha)\s*[!?.]*$",
        _re.IGNORECASE,
    )
    _is_short_simple = len(body_english.split()) <= 5 and bool(_GREETING_PATTERN.match(body_english.strip()))

    if _is_short_simple:
        print(f"[Latency Opt] Skipping sentiment LLM for short greeting: '{body_english}'")
    else:
        from medical_ai_agent.models import SentimentAnalysis
        from medical_ai_agent.llm_utils import get_gemini_llm
        try:
            sentiment_llm = get_gemini_llm().with_structured_output(SentimentAnalysis)
            sentiment_res = sentiment_llm.invoke(f"Analyze sentiment of: {body}")
            if sentiment_res.is_negative:
                await set_negative_sentiment(user_id, True)
                print(f"Recorded negative sentiment trigger: {sentiment_res.sentiment_trigger}")
            else:
                await set_negative_sentiment(user_id, False)
        except Exception as e:
            print(f"Sentiment tracking ignored: {e}")
        
    engagement_score, is_negative = await get_user_state(user_id)
    sentiment_str = "negative" if is_negative else "neutral"

    # Quick Family Loop Triggers
    family_contact = None # Get from DB if added
    if family_contact:
        # Pseudo logic for checking streak
        streak = 5 # Should be queried from medication_schedules
        if streak >= 5:
            # Positive Loop API
            print("Triggering Positive Loop to Family Member.")
        if engagement_score < 30:
            # Ghosting Loop API
            print("Triggering Ghosting Loop to Family Member: Engagement below 30.")

    # Quick Mock Contextual Weather Strategy
    import datetime
    hour = datetime.datetime.now().hour
    mock_weather = "Hot Summer Day" if 12 <= hour <= 16 else "Normal"
    
    # Step 5: Normal Flow (Processing via LangGraph)
    history = await get_chat_history(session_id, limit=10)
    
    # Simple heuristic to identify food plates instead of prescriptions
    food_image_path = None
    presc_image_path = None
    if image_path:
        if any(word in body.lower() for word in ["food", "meal", "plate", "lunch", "dinner", "breakfast"]):
            food_image_path = image_path
            print(f"Routing as Food Plate: {food_image_path}")
        else:
            presc_image_path = image_path
            print(f"Routing as Prescription: {presc_image_path}")
    
    # --- BABLE FISH LAYER: Language Detection & Inbound Translation ---
    # Intercepted earlier now. 
    pass # body_english and user_language_code already set

    initial_state = {
        "image_path": presc_image_path,
        "food_image_path": food_image_path,
        "patient_id": user_id,
        "session_id": session_id,
        "user_input": body_english, # Inject the English translation into the graph
        "chat_history": history,
        "persona_type": persona_type,
        "engagement_score": engagement_score,
        "research_iteration_count": 0,
        "user_sentiment": sentiment_str,
        "weather_context": mock_weather,
        "user_language_code": user_language_code, # Track the user's native language
        "errors": []
    }
    
    if image_path:
        print(f"Triggering pipeline WITH prescription image: {image_path}")
    else:
        print(f"Triggering pipeline WITHOUT image. Text body only: {body}")

    if return_state_only:
        return initial_state

    try:
        # LangSmith config — labels each trace for the dashboard
        langsmith_config = {
            "run_name": f"SisterNani – WhatsApp ({first_name or sender})",
            "tags": ["whatsapp", f"patient:{user_id}"],
            "metadata": {"source": "whatsapp", "patient_id": user_id, "sender": sender},
        }

        # Enforce stateful execution by using session_id as thread_id
        config = {**langsmith_config, "configurable": {"thread_id": session_id}}
        
        final_reply = ""
        final_state_ref = {}
        
        # New turn using astream to intercept Provisional Messages
        async for event in agent_graph.astream(initial_state, config=config, stream_mode="updates"):
            # 'updates' stream mode yields dictionaries of {node_name: {state_updates}}
            for node_name, state_updates in event.items():
                # Intercept the Provisional Responder
                if node_name == "provisional_responder" and "provisional_message" in state_updates:
                    prov_msg = state_updates["provisional_message"]
                    print(f"[{node_name}] Emitting provisional hold message instantly.")
                    
                    # BABLE FISH ROUTER: Translate hold message if needed
                    if user_language_code != "en-IN":
                        prov_msg_trans = await translate_outbound(prov_msg, user_language_code)
                    else:
                        prov_msg_trans = prov_msg
                        
                    await log_message(user_id, session_id, "assistant", prov_msg_trans)
                    send_whatsapp_message(sender, prov_msg_trans) # Fire and forget!
                
                # Update our rolling final state reference
                final_state_ref.update(state_updates)

        errors = final_state_ref.get("errors", [])
        if errors and not final_state_ref.get("final_message"):
            print(f"Graph executed but returned errors: {errors}")
            final_reply = "I'm sorry beta, Nani's brain is a little overwhelmed right now (Rate Limit or Network Error). Please give me 30 seconds and message me again! 🙏"
        else:
            final_reply = final_state_ref.get("final_message", "I'm sorry, I couldn't process this right now.")
        
        # Defensive: ensure final_reply is always a string (Gemini 2.5 Flash can return list of dicts)
        if isinstance(final_reply, list):
            final_reply = " ".join([str(c.get("text", "")) if isinstance(c, dict) else str(c) for c in final_reply])
        final_reply = str(final_reply)

        # --- FINAL CLEANUP: STRIP JSON LEAKAGE ---
        # Sometimes internal router JSON or Logprobs metadata can leak into the message string
        final_reply = final_reply.strip()
        if "{" in final_reply and "}" in final_reply:
             # Remove everything that looks like a JSON block at the START of the message
             final_reply = re.sub(r'^\s*\{.+?\}\s*(?=[A-Z\*\(\[{])', '', final_reply, flags=re.DOTALL)
             # Fallback if the lookahead didn't match perfectly but it still starts with {
             if final_reply.startswith("{"):
                 final_reply = re.sub(r'^\s*\{.*?\}\s*', '', final_reply, flags=re.DOTALL)
            
        # --- BABLE FISH LAYER: Outbound Translation ---
        # Translate the English response back to the user's native language.
        if user_language_code != "en-IN":
            print(f"[Language Router] Translating response back to {user_language_code}.")
            final_reply_translated = await translate_outbound(final_reply, user_language_code)
        else:
            final_reply_translated = final_reply

        await log_message(user_id, session_id, "assistant", final_reply_translated)
        send_whatsapp_message(sender, final_reply_translated) # Text goes INSTANTLY
        
        # --- BACKGROUND TTS Audio Generation ---
        if base_url:
            def bg_tts_worker(text: str, user_phone: str, url_base: str, lang_code: str):
                try:
                    from medical_ai_agent.voice import generate_sarvam_tts
                    audio_filename = f"outbound_voice_{uuid.uuid4().hex[:8]}.ogg"
                    audio_filepath = os.path.join(UPLOAD_DIR, audio_filename)
                    
                    final_out = asyncio.run(generate_sarvam_tts(text, lang_code, audio_filepath))
                    if final_out:
                        audio_filename_final = os.path.basename(final_out)
                        
                        # --- GCP Upload Logic ---
                        # Upload to Google Cloud Storage first
                        try:
                            gcs_media_url = upload_audio_to_gcs(final_out, audio_filename_final)
                            print(f"Uploaded outbound TTS to GCS: {gcs_media_url}")
                            # Clean up the local file after successful upload to save ephemeral container space
                            if os.path.exists(final_out):
                                os.remove(final_out)
                            final_media_url = gcs_media_url
                        except Exception as gcs_err:
                            print(f"GCS upload failed, falling back to local server URL: {gcs_err}")
                            final_media_url = f"{str(url_base).rstrip('/')}/audio/{audio_filename_final}"
                            
                        # Send WhatsApp message with Voice Note
                        send_whatsapp_message(user_phone, body="", media_url=final_media_url)
                except Exception as e:
                    print("Sarvam TTS generation failed:", e)

            import threading
            threading.Thread(target=bg_tts_worker, args=(final_reply, sender, base_url, user_language_code)).start()
        
        # Trigger Long-Term Memory Extraction asynchronously so it doesn't block the UI
        try:
            import asyncio
            from medical_ai_agent.nodes.memory_manager import extract_and_store_memories_async
            asyncio.create_task(extract_and_store_memories_async(user_id, session_id))
        except Exception as t_err:
            print(f"Failed to start memory extraction async task: {t_err}")
        
        return final_reply_translated
        
    except Exception as e:
        print(f"Graph execution failed: {e}")
        error_reply = "I'm having some trouble processing this right now. Please try again or consult your doctor! 🙏"
        await log_message(user_id, session_id, "assistant", error_reply)
        send_whatsapp_message(sender, error_reply)
        return error_reply


@app.post("/webhook/whatsapp")
async def twilio_whatsapp_webhook(
    request: Request,
    background_tasks: BackgroundTasks
):
    """
    Endpoint configured in the Twilio Console to catch incoming WhatsApp messages.
    """
    # Parse form data dynamically
    form_data = dict(await request.form())
    print("\n--- INCOMING TWILIO PAYLOAD ---")
    for key, value in form_data.items():
        print(f"{key}: {value}")
    print("-------------------------------\n")
    From = form_data.get("From", "")
    Body = form_data.get("Body", "")
    
    try:
        NumMedia = int(form_data.get("NumMedia", 0))
    except ValueError:
        NumMedia = 0
        
    print(f"Received webhook from {From}\nText: {Body}\nMedia attached: {NumMedia}")
    
    media_url = None
    content_type = None
    if NumMedia > 0:
        media_url = form_data.get("MediaUrl0")
        content_type = form_data.get("MediaContentType0", "")
                
    # Extract the base URL so Twilio knows where to fetch our generated MP3s
    base_url = str(request.base_url)
    
    # 1. Onboarding Pre-OCR Disease Check & Wait Message Logic
    user_id, onboarding_step, persona_type, first_name = await get_or_create_user(From)
    
    # 2. Handle Inbound Audio (Voice Notes)
    if NumMedia > 0 and content_type and content_type.startswith("audio/"):
        print(f"[Voice] Inbound audio detected from {From}. Content-Type: {content_type}")
        try:
            # Download audio file
            filename = f"voice_note_{uuid.uuid4().hex[:8]}.ogg"
            filepath = download_twilio_media(media_url, filename)
            
            # Detect language snippet or assume Hindi for transcription
            # Sarvam STT works better if the language is specified.
            # We'll default to 'hi-IN' but could ideally detect from a short segment.
            transcription = await transcribe_audio(filepath, "hi-IN")
            if transcription:
                print(f"[Voice] Transcription Success: '{transcription}'")
                Body = transcription # Overwrite Body so it flows into the normal text pipeline
            else:
                print("[Voice] Transcription returned empty string.")
        except Exception as ve:
            print(f"[Voice] Audio processing failed: {ve}")

    if NumMedia > 0 and not content_type.startswith("audio/") and onboarding_step < 6:
        # Patient uploaded prescription before finishing onboarding questions
        response_xml = '''<Response><Message>⚠️ Please answer the profile questions before sending your prescription! I need to know your health history to keep you safe.</Message></Response>'''
        return PlainTextResponse(response_xml, media_type="application/xml")
        
    response_xml = "<Response></Response>"
    if onboarding_step >= 6:
        # Check if it's a correction/confirmation
        body_stripped = Body.strip().lower()
        is_correction = body_stripped == "verified" or \
                        re.match(r'(\d+)\s+([A-Za-z][A-Za-z\s\-]+)', Body)
        if not is_correction:
            # Complex query / Image upload: send sync wait message
            response_xml = '''<Response><Message>⏳ Please wait for some time. We are processing your request immediately...</Message></Response>'''
                
    # Run the heavy LangGraph processing in the background so we don't timeout the Twilio Webhook (15 sec limit)
    # Media download and transcription are offloaded to this task for true async!
    background_tasks.add_task(process_patient_request, sender=From, body=Body, base_url=base_url, media_url=media_url, content_type=content_type)
    
    # Twilio expects an empty TwiML response acknowledging receipt, or a <Message>
    return PlainTextResponse(response_xml, media_type="application/xml")


async def _handle_prescription_correction_with_reply(user_id: str, sender: str, body: str) -> tuple[bool, str]:
    """
    Detects prescription correction replies and updates the stored prescription.
    
    Supported formats:
      - "2 Metformin"              → update medicine #2 to Metformin
      - "1 Paracetamol, 3 Allegra" → update medicines #1 and #3
      - "✅" or "confirm"          → acknowledge confirmation
    
    Returns True and the reply string if the message was a correction (handled), False otherwise.
    """
    body_stripped = body.strip()
    
    # Check for confirmation reply - STRICTLY 'verified'
    if body_stripped.lower() == "verified":
        try:
            async with get_db_connection() as conn:
                # Fetch latest unverified prescription JSON to validate medicines
                result = await conn.fetchrow(
                    "SELECT extracted_json FROM prescriptions WHERE user_id = $1 ORDER BY created_at DESC LIMIT 1",
                    user_id
                )
                
                if result and result['extracted_json']:
                    prescription_json = result['extracted_json']
                import json
                if isinstance(prescription_json, str):
                    prescription_json = json.loads(prescription_json)
                
                medicines = prescription_json.get("medicines", [])
                
                if medicines:
                    # Run fast existence check
                    print(f"[{user_id}] Initializing fast medicine existence check for {len(medicines)} items...")
                    import concurrent.futures
                    from langchain_community.utilities import GoogleSerperAPIWrapper
                    
                    try:
                        from duckduckgo_search import DDGS
                        ddgs_available = True
                    except ImportError:
                        ddgs_available = False
                        print("duckduckgo_search not installed. DDGS fallback disabled.")
                    
                    serper_active = bool(os.getenv("SERPER_API_KEY"))
                    failed_medicines = []
                    
                    search = GoogleSerperAPIWrapper() if serper_active else None
                    
                    def check_medicine(med_name):
                        # Use quoted search to force exact match
                        clean_name = med_name.strip().replace('"', '')
                        query = f'"{clean_name}" drug indications uses dosage'
                        
                        # 1. Try Google Serper First
                        if search:
                            try:
                                res = search.run(query)
                                # Strict check: must be long enough AND contain the medicine name itself (case-insensitive)
                                if len(res) >= 150 and clean_name.lower() in res.lower() and "No results found" not in res:
                                    return None # Success, medicine exists
                                else:
                                    print(f"Google results inconclusive for {clean_name} (Length: {len(res)})")
                            except Exception as e:
                                print(f"Google Search failed for {med_name}: {e}")
                                
                        # 2. Fallback to DuckDuckGo (either Serper is off, failed, or thought it was fake)
                        if ddgs_available:
                            try:
                                print(f"Trying DuckDuckGo fallback for: {clean_name}")
                                with DDGS() as ddgs:
                                    # Use a slightly different query for diversity
                                    results = list(ddgs.text(f"'{clean_name}' medication facts", max_results=2))
                                    if results:
                                        # Combine titles and snippets for checking
                                        combined = " ".join([r.get('body', '') + r.get('title', '') for r in results])
                                        if clean_name.lower() in combined.lower() and len(combined) > 100:
                                            # Got a valid hit on DDGS!
                                            return None 
                                    print(f"DuckDuckGo results inconclusive for {clean_name}")
                            except Exception as e:
                                print(f"DuckDuckGo Search failed for {med_name}: {e}")
                        
                        # Both searches failed or returned no results. It's fake.
                        return med_name
                        
                    # Use ThreadPoolExecutor to run searches in parallel
                    # Giving it a 5 second timeout to accommodate two possible API hits
                    with concurrent.futures.ThreadPoolExecutor(max_workers=len(medicines)) as executor:
                        future_to_med = {executor.submit(check_medicine, med.get("name")): med for med in medicines}
                        for future in concurrent.futures.as_completed(future_to_med, timeout=5.0):
                            med_name = future_to_med[future].get("name")
                            try:
                                fake_med = future.result()
                                if fake_med:
                                    failed_medicines.append(fake_med)
                            except concurrent.futures.TimeoutError:
                                print(f"⚠️ Search check for {med_name} timed out. Blocking verification.")
                                timeout_reply = "⏳ Nani's medical database is taking too long to respond right now. Please wait a few moments and type *'Verified'* again."
                                send_whatsapp_message(sender, timeout_reply)
                                return True, timeout_reply
                            except Exception as e:
                                print(f"⚠️ Exception during search for {med_name}: {e}")
                    
                    if failed_medicines:
                        # Blocking verification if fake medicines found
                        med_list_str = ", ".join(failed_medicines)
                        reply = f"⚠️ I couldn't verify the existence of the following medicines: *{med_list_str}*.\n\nPlease check your spelling and reply with a correction (e.g., _\"1 CorrectName\"_)."
                        send_whatsapp_message(sender, reply)
                        return True, reply
            
            # If all valid, or if search skipped/timed-out, proceed with finalizing.
            # Mark the latest prescription for this user as verified
            async with get_db_connection() as conn:
                await conn.execute(
                    "UPDATE prescriptions SET is_verified = TRUE WHERE user_id = $1 AND prescription_id = (SELECT prescription_id FROM prescriptions WHERE user_id = $2 ORDER BY created_at DESC LIMIT 1)",
                    user_id, user_id
                )
            
            reply = "✅ *Prescription verified!* Nani will now analyze your medicines for safety.\n\n🔔 *Hi beta,* how I can help you today? Do you feel any pain? Anything else specific you are facing currently? 💊"
            send_whatsapp_message(sender, reply)
            print(f"[Correction] Patient {user_id} verified prescription.")
            return True, reply
        except Exception as e:
            print(f"[Correction] Error marking verified: {e}")
            return False, ""
    
    # Check for correction pattern: "number name" (e.g., "2 Metformin 500mg")
    # Must explicitly start the line with the digit to avoid false positives (like "6 months")
    correction_pattern = re.compile(r'^(\d+)\s+([^,]+)$')
    corrections = []
    
    # Check line-by-line in case the user sent multiple corrections with newlines
    for line in body_stripped.split('\n'):
        match = correction_pattern.search(line.strip())
        if match:
            corrections.append(match.groups())
    
    if not corrections:
        return False, ""  # Not a correction reply — let normal flow handle it
    
    # Fetch the latest prescription from DB
    try:
        async with get_db_connection() as conn:
            result = await conn.fetchrow(
                "SELECT extracted_json FROM prescriptions WHERE user_id = $1 ORDER BY created_at DESC LIMIT 1",
                user_id
            )
            
            if not result or not result['extracted_json']:
                return False, ""  # No prescription found — not a correction
            
            prescription_json = result['extracted_json']
            import json
            if isinstance(prescription_json, str):
                prescription_json = json.loads(prescription_json)
                
            medicines = prescription_json.get("medicines", [])
            
            if not medicines:
                return False, ""
        
        # Apply corrections
        applied = []
        failed = []
        for num_str, new_name in corrections:
            idx = int(num_str) - 1  # Convert 1-indexed to 0-indexed
            if 0 <= idx < len(medicines):
                old_name = medicines[idx].get("name", "Unknown")
                medicines[idx]["name"] = new_name.strip()
                medicines[idx]["verified_source"] = "Patient Correction"
                applied.append(f"#{num_str}: {old_name} → *{new_name.strip()}*")
                print(f"[Correction] Medicine #{num_str}: '{old_name}' → '{new_name.strip()}'")
            else:
                failed.append(f"⚠️ Could not update #{num_str}: Only {len(medicines)} medicines found.")
                print(f"[Correction] Invalid medicine number: {num_str} (only {len(medicines)} medicines)")
        
        if not applied and not failed:
            return False, ""
        
        # Save updated prescription back to DB
        prescription_json["medicines"] = medicines
        
        async with get_db_connection() as conn:
            await conn.execute(
                "UPDATE prescriptions SET extracted_json = $1 WHERE user_id = $2 AND prescription_id = (SELECT prescription_id FROM prescriptions WHERE user_id = $3 ORDER BY created_at DESC LIMIT 1)",
                json.dumps(prescription_json), user_id, user_id
            )
        
        # Send confirmation to patient
        reply_lines = []
        if applied:
            reply_lines.append("✅ *Prescription Updated!*")
            for change in applied:
                reply_lines.append(f"  {change}")
        
        if failed:
            reply_lines.append("")
            for f in failed:
                reply_lines.append(f)
                
        reply_lines.extend([
            "",
            "If everything looks correct now, please type *'Verified'* to confirm so Nani can safely analyze your medicines. 💊"
        ])
        
        reply = "\n".join(reply_lines)
        send_whatsapp_message(sender, reply)
        print(f"[Correction] Applied {len(applied)} correction(s), {len(failed)} failed for patient {user_id}")
        return True, reply
        
    except Exception as e:
        print(f"[Correction] Error handling correction: {e}")
        return False  # Let normal flow handle it


# --- WEB UI ENDPOINTS ---
from fastapi.responses import HTMLResponse
import json

@app.get("/", response_class=HTMLResponse)
async def serve_web_ui():
    """Serves the simple Web UI for testing Sister Nani without WhatsApp."""
    filepath = os.path.join(os.path.dirname(__file__), "index.html")
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>Web UI not found.</h1><p>Expected index.html in the same directory as api.py.</p>"

from pydantic import BaseModel

class SyncChatRequest(BaseModel):
    phone: str
    message: str

@app.post("/api/chat/sync")
async def sync_web_chat(req: SyncChatRequest):
    """Direct, synchronous chat endpoint for the Web UI to eliminate database polling latency."""
    # Run synchronously and wait for the returned string
    reply = await process_patient_request(req.phone, req.message)
    return {"reply": reply}

@app.get("/api/history")
async def get_web_history(phone: str):
    """Allows the Web UI to fetch initial chat history on load."""
    user_id, _, _, _ = await get_or_create_user(phone)
    history = await get_chat_history_by_user(user_id, limit=50)
    return {"history": history}

@app.delete("/api/user")
async def delete_web_user(phone: str):
    """Deletes the user and their history to restart the onboarding process."""
    try:
        async with get_db_connection() as conn:
            # Get user_id first
            row = await conn.fetchrow("SELECT user_id FROM users WHERE whatsapp_number = $1", phone)
            if row:
                user_id = row['user_id']
                # Delete chat history, prescriptions, and then user
                await conn.execute("DELETE FROM chat_history WHERE user_id = $1", user_id)
                await conn.execute("DELETE FROM prescriptions WHERE user_id = $1", user_id)
                await conn.execute("DELETE FROM users WHERE user_id = $1", user_id)
                return {"status": "success", "message": "User profile and history deleted."}
            return {"status": "not_found", "message": "User not found."}
    except Exception as e:
        return {"status": "error", "message": str(e)}

from fastapi import UploadFile, File
import shutil

@app.post("/api/upload")
async def upload_web_media(file: UploadFile = File(...)):
    """Handles image uploads from the Web UI."""
    try:
        file_extension = file.filename.split(".")[-1]
        filename = f"web_upload_{uuid.uuid4().hex[:8]}.{file_extension}"
        filepath = os.path.join(UPLOAD_DIR, filename)
        
        with open(filepath, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        return {"status": "success", "image_path": filepath}
    except Exception as e:
        return {"status": "error", "message": str(e)}

@app.post("/api/upload_audio_web")
async def upload_audio_web(file: UploadFile = File(...), language_code: str = Form("en-IN")):
    """Upload audio from the Web UI mic and transcribe it to text."""
    try:
        file_extension = file.filename.split(".")[-1]
        filename = f"web_audio_{uuid.uuid4().hex[:8]}.{file_extension}"
        filepath = os.path.join(UPLOAD_DIR, filename)
        
        with open(filepath, "wb") as buffer:
            import shutil
            shutil.copyfileobj(file.file, buffer)
            
        # Try Sarvam first, fallback to Gemini STT if needed
        # As per the logic in voice.py, we can just use the exposed method
        from medical_ai_agent.voice import transcribe_audio
        transcription = await transcribe_audio(filepath, language_code)
        
        if not transcription:
            from medical_ai_agent.llm_utils import transcribe_audio_gemini
            transcription = transcribe_audio_gemini(filepath)
            
        return {"status": "success", "text": transcription}
    except Exception as e:
        return {"status": "error", "message": str(e)}


from fastapi import WebSocket, WebSocketDisconnect
import json
import asyncio

@app.websocket("/api/chat/stream")
async def stream_web_chat(websocket: WebSocket):
    await websocket.accept()
    try:
        data = await websocket.receive_json()
        phone = data.get("phone", "web_user")
        body = data.get("message", "")
        image_path = data.get("image_path") # Extract uploaded image path if any
        
        # We reuse the robust state-assembly logic from process_patient_request.
        # If the user is in onboarding or submits a correction, it returns a string reply instantly.
        # If the user needs the graph, it returns the compiled `initial_state` dictionary.
        result = await process_patient_request(phone, body, image_path=image_path, return_state_only=True)
        
        if isinstance(result, str):
            # Handled synchronously (Onboarding or Correction)
            await websocket.send_json({"type": "chunk", "content": result})
            await websocket.send_json({"type": "done"})
            return
            
        initial_state = result
        user_id = initial_state["patient_id"]
        session_id = initial_state["session_id"]
        
        # If it's an image upload or high triage level, notify UI to wait
        if image_path or initial_state.get("triage_level", 1) >= 3:
            await websocket.send_json({"type": "log", "content": "⏳ Please wait for some time. We are processing your request immediately..."})
            
        # LangSmith config for trace grouping and Checkpointer State
        langsmith_config = {
            "run_name": f"SisterNani – WebStream ({phone})",
            "tags": ["web_stream", f"patient:{user_id}"],
            "metadata": {"source": "web_stream", "patient_id": user_id},
            "configurable": {"thread_id": session_id}
        }
        
        # Send the initial user message to the logs panel
        await websocket.send_json({"type": "log", "content": f"👤 USER: {body}"})
        
        # Stream events live from the graph
        final_reply = ""
        tracked_final_message = ""
        async for event in agent_graph.astream_events(initial_state, version="v2", config=langsmith_config):
            kind = event["event"]
            node_name = event["name"]
            
            # Text Chunk Stream - Only from nodes intended to chat with user
            if kind == "on_chat_model_stream":
                # Version v2 of astream_events: node_name is the model name, we need to check the metadata
                # for the parent node name.
                parent_node = event.get("metadata", {}).get("langgraph_node", "")
                
                if parent_node in ["persona", "triage_and_respond", "persona_synthesizer"]:
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, 'content') and isinstance(chunk.content, str):
                        content = chunk.content
                        if "---SPLIT---" in content:
                            parts = content.split("---SPLIT---")
                            for i, part in enumerate(parts):
                                if part.strip():
                                    final_reply += part
                                    await websocket.send_json({"type": "chunk", "content": part})
                                if i < len(parts) - 1:
                                    final_reply += "---SPLIT---"
                                    await websocket.send_json({"type": "new_bubble"})
                        else:
                            final_reply += content
                            await websocket.send_json({"type": "chunk", "content": content})
                            
                # Route internal JSON streaming to the Web UI Log Panel
                elif parent_node in ["reasoning", "l2_reasoning"]:
                    chunk = event.get("data", {}).get("chunk")
                    if chunk and hasattr(chunk, 'content') and isinstance(chunk.content, str):
                        # Use type: log to put it in the background console, not the chat bubble
                        await websocket.send_json({"type": "log", "content": chunk.content})
                    
            # Node execution start
            elif kind == "on_chain_start":
                if node_name not in ["ChatGoogleGenerativeAI", "RunnableSequence", "StateGraph", "LangGraph", "__start__", "Pregel"]:
                    await websocket.send_json({"type": "log", "content": f"▶️ STARTED NODE: {node_name}..."})
                    
                    if node_name in ["context_retrieval", "context_retrieval_fast"]:
                        await websocket.send_json({"type": "chunk", "content": "⏳ *We are processing your request. Please wait for some time (approx. 10 seconds)...*\n\n"})
                        await websocket.send_json({"type": "new_bubble"})
                    
            # Node execution completion & output
            elif kind == "on_chain_end":
                output_data = event.get("data", {}).get("output")
                
                # INTERCEPT PROVISIONAL MESSAGE FOR WEB UI
                if node_name == "provisional_responder":
                    if isinstance(output_data, dict) and "provisional_message" in output_data:
                        prov_msg = output_data["provisional_message"]
                        await websocket.send_json({"type": "chunk", "content": prov_msg})
                        await websocket.send_json({"type": "new_bubble"})
                        await websocket.send_json({"type": "log", "content": "🧠 Sending chart to Deep Medical Brain..."})
                
                # TRACK FINAL MESSAGE UPDATES
                if isinstance(output_data, dict):
                    # Check top-level
                    if "final_message" in output_data:
                        tracked_final_message = output_data["final_message"]
                    # Check if nested by node name (common in LangGraph state updates)
                    elif node_name in output_data and isinstance(output_data[node_name], dict) and "final_message" in output_data[node_name]:
                        tracked_final_message = output_data[node_name]["final_message"]

                if node_name not in ["ChatGoogleGenerativeAI", "RunnableSequence", "StateGraph", "LangGraph", "__start__", "Pregel"]:
                    if output_data and isinstance(output_data, dict):
                        # Filter out massive strings like whole histories or RAG text to keep logs readable
                        clean_out = {}
                        for k, v in output_data.items():
                            if k not in ["chat_history", "patient_context", "retrieved_guidelines"]:
                                # Convert Pydantic models (like ClinicalAssessment) to dict for JSON serialization
                                clean_out[k] = v.dict() if hasattr(v, "dict") else str(v)
                                
                        if clean_out:
                            pretty_json = json.dumps(clean_out, indent=2)
                            await websocket.send_json({"type": "log", "content": f"✅ FINISHED NODE: {node_name}\nSTATE UPDATES:\n{pretty_json}"})
                    
        # Fallback for non-streaming nodes (like OCR verification or simple triage)
        # Also ensure that if the graph produced a final_message that is more complete than a partial stream, we send it.
        # We always prefer the tracked message for prescriptions to ensure the formatting and split work.
        if tracked_final_message and (not final_reply or "Prescription Extracted" in tracked_final_message):
            if "---SPLIT---" in tracked_final_message:
                parts = [p.strip() for p in tracked_final_message.split("---SPLIT---") if p.strip()]
                
                # If we already sent something but are now overriding with a better prescription text
                if final_reply and "Prescription Extracted" in tracked_final_message:
                    await websocket.send_json({"type": "new_bubble"})

                for i, part in enumerate(parts):
                    if part.strip():
                        await websocket.send_json({"type": "chunk", "content": part.strip()})
                    if i < len(parts) - 1:
                        await websocket.send_json({"type": "new_bubble"})
                final_reply = "---SPLIT---".join(parts)
            else:
                if final_reply:
                    if "Prescription Extracted" in tracked_final_message:
                        final_reply = tracked_final_message
                        await websocket.send_json({"type": "chunk", "content": "\n\n" + final_reply})
                else:
                    final_reply = tracked_final_message
                    await websocket.send_json({"type": "chunk", "content": final_reply})
            
        # Post-processing: Log to DB and Trigger Memory
        if final_reply:
            await log_message(user_id, session_id, "assistant", final_reply)
            try:
                from medical_ai_agent.nodes.memory_manager import extract_and_store_memories_async
                asyncio.create_task(extract_and_store_memories_async(user_id, session_id))
            except Exception as t_err:
                print(f"Failed to start memory extraction task: {t_err}")

        # --- Send 'done' for text FIRST so UI clears 'isWaiting' state ---
        await websocket.send_json({"type": "done", "status": "text_complete"})

        # --- BACKGROUND TTS Audio Generation ---
        if final_reply:
            try:
                from medical_ai_agent.voice import generate_sarvam_tts
                lang_code = initial_state.get("user_language_code", "en-IN")
                audio_filename = f"web_outbound_voice_{uuid.uuid4().hex[:8]}.ogg"
                audio_filepath = os.path.join(UPLOAD_DIR, audio_filename)
                
                # Generate audio
                final_out = await generate_sarvam_tts(final_reply, lang_code, audio_filepath)
                if final_out:
                    audio_filename_final = os.path.basename(final_out)
                    final_media_url = f"/audio/{audio_filename_final}"
                    print(f"Generated Web outbound TTS: {final_media_url}")
                    await websocket.send_json({"type": "audio", "url": final_media_url})
            except Exception as e:
                print(f"Web TTS generation failed: {e}")

        # Final cleanup or signal
        # await websocket.send_json({"type": "done", "status": "audio_complete"})
        
    except WebSocketDisconnect:
        print("WebSocket client disconnected")
    except Exception as e:
        print(f"WebSocket Error: {e}")
        try:
            await websocket.send_json({"type": "error", "content": str(e)})
        except:
            pass

if __name__ == "__main__":
    import uvicorn
    print("\nStarting Twilio WhatsApp Webhook Server on port 8000...")
    print("Run `ngrok http 8000` to expose this to the internet!\n")
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=True)
