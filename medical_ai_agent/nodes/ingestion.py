import logging
import json
import os
from medical_ai_agent.database import get_db_connection
from thefuzz import process, fuzz
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_core.messages import HumanMessage, SystemMessage
from medical_ai_agent.state import AgentState
from medical_ai_agent.models import PrescriptionExtraction, VerifiedMedicineMetadata
from medical_ai_agent.llm_utils import get_gemini_llm
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

# Base paths
PG_URI = config.PG_URI

async def ocr_extraction_node(state: AgentState):
    """
    Layer 1: OCR & Extraction using Gemini 2.5 Flash with LOGPROBS-BASED CONFIDENCE.
    
    Two-pass approach:
      Pass 1: Raw JSON output WITH logprobs enabled → compute real confidence scores
      Pass 2: Parse JSON into PrescriptionExtraction → assign per-medicine confidence
    """
    print("--- LAYER 1: INGESTION (OCR & EXTRACTION with Logprobs Confidence) ---")
    image_path = state.get("image_path")
    
    if not image_path or not os.path.exists(image_path):
        return {"errors": ["No valid image_path provided to OCR node."]}
    
    # --- PASS 1: Raw extraction WITH logprobs (native google-genai SDK) ---
    prompt = """You are an expert medical transcriptionist. Extract the information from the provided prescription image.
    
    Output ONLY valid JSON matching this exact schema:
    {
        "doctor_name": "string or null",
        "date": "string or null",
        "symptoms": ["list of symptoms"],
        "medicines": [
            {
                "name": "medicine name",
                "strength": "strength or null",
                "frequency": "frequency or null",
                "instructions": "instructions or null"
            }
        ],
        "uncertain": true or false
    }
    
    ANTI-HALLUCINATION RULES:
    - If any text (especially medicine names) is illegible or unclear, DO NOT guess. Set 'uncertain' to true.
    - Output ONLY the JSON object, no markdown fences, no explanation."""
    
    import base64
    import json as json_module
    from google.genai.types import Part
    from medical_ai_agent.llm_utils import call_gemini_with_logprobs, compute_logprobs_confidence, compute_segment_confidence
    
    try:
        
        print(f"Processing image: {image_path}")
        
        with open(image_path, "rb") as image_file:
            image_bytes = image_file.read()
            
        file_extension = image_path.split(".")[-1].lower()
        mime_type = "image/jpeg"
        if file_extension == "png": mime_type = "image/png"
        elif file_extension == "webp": mime_type = "image/webp"

        # Build content parts for native google-genai SDK
        contents = [
            prompt,
            Part.from_bytes(data=image_bytes, mime_type=mime_type),
        ]
        
        print("Model is extracting data WITH logprobs enabled...")
        result = await call_gemini_with_logprobs(
            messages_content=contents,
            model_name="gemini-2.5-flash",
            temperature=0,
            top_logprobs=5
        )
        
        raw_text = result["text"]
        logprobs_result = result["logprobs_result"]
        
        # --- Compute confidence from logprobs ---
        confidence_result = compute_logprobs_confidence(logprobs_result)
        overall_confidence = confidence_result["overall_confidence"]
        token_details = confidence_result["token_details"]
        min_confidence = confidence_result["min_confidence"]
        
        if overall_confidence is not None:
            print(f"[Logprobs] Overall confidence: {overall_confidence:.4f}")
            print(f"[Logprobs] Min token confidence: {min_confidence:.4f}")
            print(f"[Logprobs] Total tokens scored: {len(token_details)}")
        else:
            print("[Logprobs] WARNING: Could not extract logprobs. Using fallback confidence.")
        
        # --- PASS 2: Parse JSON into Pydantic ---
        content = raw_text.strip()
        
        # Strip markdown fences if present
        if content.startswith("```json"):
            content = content[7:]
        if content.startswith("```"):
            content = content[3:]
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()
        
        parsed_json = json_module.loads(content)
        extracted_data = PrescriptionExtraction(**parsed_json)
        
        # --- Assign per-medicine confidence ---
        if token_details and extracted_data.medicines:
            for med in extracted_data.medicines:
                med_confidence = compute_segment_confidence(token_details, med.name)
                if med_confidence is not None:
                    med.ocr_confidence = med_confidence
                    print(f"[Logprobs] Medicine '{med.name}' confidence: {med_confidence:.4f}")
                else:
                    # Token not found in the segment map; use overall as fallback
                    med.ocr_confidence = overall_confidence
                    print(f"[Logprobs] Medicine '{med.name}' using overall confidence: {overall_confidence}")
        
        # --- Confidence-based decision logic ---
        if overall_confidence is None:
            # Logprobs not available → fall back to self-reported uncertainty
            final_confidence = 0.85
            needs_review = extracted_data.uncertain
        elif overall_confidence < 0.6:
            # Very low confidence → always flag for human review
            final_confidence = overall_confidence
            needs_review = True
            print(f"[Logprobs] [LOW] confidence ({overall_confidence:.3f}) - Flagging for pharmacist review")
        elif overall_confidence < 0.8:
            # Medium confidence -> combine with self-reported uncertainty
            final_confidence = overall_confidence
            needs_review = extracted_data.uncertain
            print(f"[Logprobs] [MEDIUM] confidence ({overall_confidence:.3f}) - Using self-report too: uncertain={extracted_data.uncertain}")
        else:
            # High confidence
            final_confidence = overall_confidence
            needs_review = False
            print(f"[Logprobs] [HIGH] confidence ({overall_confidence:.3f})")
        
        return {
            "extracted_prescription": extracted_data,
            "ocr_confidence": round(final_confidence, 4),
            "needs_human_review": needs_review,
            "image_path": None # Clear to prevent infinite OCR loops
        }
        
    except json_module.JSONDecodeError as e:
        logger.error(f"JSON Parse Error: {str(e)}")
        print(f"[Logprobs] Raw content that failed to parse: {raw_text[:200] if 'raw_text' in dir() else 'N/A'}")
        return await _ocr_extraction_fallback(state)
    except Exception as e:
        logger.error(f"Logprobs OCR Error: {str(e)}")
        return await _ocr_extraction_fallback(state)

async def _ocr_extraction_fallback(state: AgentState):
    """
    Fallback OCR path when logprobs are unavailable.
    Uses structured output (no logprobs) with self-reported uncertainty.
    """
    print("--- FALLBACK: Using structured output OCR (no logprobs) ---")
    image_path = state.get("image_path")
    
    if not image_path or not os.path.exists(image_path):
        return {"errors": ["No valid image_path provided to OCR node."]}
    
    try:
        structured_llm = get_gemini_llm(
            model_name="gemini-2.5-flash", 
            temperature=0, 
            structured_output=PrescriptionExtraction
        )
    except Exception as e:
        logger.error(f"Fallback Gemini init failed: {e}")
        return {"errors": [f"OCR Gemini Init Error: {e}"]}
    
    prompt = """You are an expert medical transcriptionist. Extract the information from the provided prescription image.
    Follow the schema strictly.
    ANTI-HALLUCINATION RULE: If any text (especially medicine names) is illegible or unclear, 
    DO NOT guess. Set the 'uncertain' flag to true."""
    
    try:
        import base64
        
        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("utf-8")
            
        file_extension = image_path.split(".")[-1].lower()
        mime_type = "image/jpeg"
        if file_extension == "png": mime_type = "image/png"
        elif file_extension == "webp": mime_type = "image/webp"

        message = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_data}"}}
            ]
        )
        
        extracted_data = await structured_llm.ainvoke([message])
        
        return {
            "extracted_prescription": extracted_data,
            "ocr_confidence": 0.85,  # Conservative fallback — NOT logprobs-based
            "needs_human_review": extracted_data.uncertain
        }
        
    except Exception as e:
        logger.error(f"Fallback OCR Error: {str(e)}")
        return {"errors": [f"OCR Error: {str(e)}"]}

async def verification_loop_node(state: AgentState):
    """
    Layer 1: Verification Loop (Self-healing).
    Corrects extraction errors using fuzzy matching (SQLite) and external search (Serper).
    """
    print("--- LAYER 1: VERIFICATION LOOP ---")
    prescription = state.get("extracted_prescription")
    
    if not prescription or not prescription.medicines:
         return {"extracted_prescription": prescription}
    
    # Connect to local PostgreSQL DB
    try:
        async with get_db_connection() as conn:
            rows = await conn.fetch("SELECT brand_name FROM medicines_master")
            db_medicines = [row['brand_name'] for row in rows]
    except Exception as e:
        print(f"PostgreSQL connect error: {e}. Falling back to default list.")
        db_medicines = ["Asthalin", "Paracetamol", "Digoxin", "Amoxicillin"]
        
    verified_medicines = []
    
    # Optional setup for Serper API
    serper_active = bool(os.getenv("SERPER_API_KEY"))
    if serper_active:
         search = GoogleSerperAPIWrapper()
    
    # Initialize Gemini for Structuring Serper Output
    try:
        structured_llm = get_gemini_llm(
            model_name="gemini-2.5-flash",
            temperature=0,
            structured_output=VerifiedMedicineMetadata
        )
    except Exception as e:
        print(f"Gemini init failed for verification: {e}")
        structured_llm = None
        
    for med in prescription.medicines:
        original_name = med.name
        corrected_name = original_name
        
        # Run fuzzy matching
        # process.extractOne returns a tuple: (Match String, Score)
        best_match = process.extractOne(original_name, db_medicines, scorer=fuzz.token_sort_ratio)
        
        if best_match and best_match[1] >= 85: # High confidence fuzzy match
            print(f"Verification: Correcting '{original_name}' strongly matches '{best_match[0]}' (Score: {best_match[1]}).")
            corrected_name = best_match[0]
            med.name = corrected_name
            med.verified_source = "1mg Local DB"
        else:
             print(f"Verification: '{original_name}' not in local DB with high confidence.")
             if serper_active and structured_llm:
                 print(f"Searching via Serper API to confirm spelling and details...")
                 try:
                     search_res = search.run(f"{original_name} medicine indications side effects")
                     print(f"Serper API Snippet: {search_res[:100]}...")
                     
                     # Force LLM to structure the raw snippet to prevent DeepSeek Hallucination
                     prompt = f"Analyze this search snippet for the medicine '{original_name}':\n\n{search_res}\n\nExtract the official name, its medical usage/indications, and common side effects."
                     
                     structured_meta = structured_llm.invoke([
                         SystemMessage(content="You are an expert pharmacist AI. Process messy google search snippets into strict verified JSON data. Never guess. Only extract facts found in the text."),
                         HumanMessage(content=prompt)
                     ])
                     
                     if structured_meta:
                         print(f"Verified Info Extracted -> Name: {structured_meta.name}, Usage: {structured_meta.usage[:30]}...")
                         med.name = structured_meta.name
                         med.verified_usage = structured_meta.usage
                         med.verified_side_effects = structured_meta.side_effects
                         med.verified_source = "Google Serper API"
                         
                 except Exception as e:
                     print(f"Serper/Gemini Extraction failed: {e}")
             else:
                 print("Serper/Gemini API key not found. Skipping external search.")
                 
             if not med.verified_source:
                 med.verified_source = "Unverified"
             
        # Append the verified object
        verified_medicines.append(med)
        
    # Update the prescription object
    prescription.medicines = verified_medicines
    
    # --- SAVE TO DATABASE ---
    patient_id = state.get("patient_id")
    try:
        import uuid
        new_prescription_id = str(uuid.uuid4())
        
        async with get_db_connection() as conn:
            # We save it as JSONB, is_verified=False
            await conn.execute(
                "INSERT INTO prescriptions (prescription_id, user_id, extracted_json, is_verified) VALUES ($1, $2, $3, FALSE)",
                new_prescription_id, patient_id, json.dumps(prescription.dict() if hasattr(prescription, "dict") else prescription)
            )
        print(f"✅ [Prescription Save] Saved unverified prescription for patient {patient_id} to DB.")
    except Exception as e:
        print(f"❌ [Prescription Save] Failed to save prescription: {e}")

    # --- Format WhatsApp/WebUI Message ---
    message_text = await _send_prescription_confirmation(state, prescription)
    
    return {
        "extracted_prescription": prescription,
        "final_message": message_text
    }


def _format_prescription_message(state: AgentState, prescription, first_name: str = None) -> str:
    """
    Formats the verified prescription data into a readable WhatsApp message.
    """
    name = first_name or "Patient"
    overall_confidence = state.get("ocr_confidence", 0)
    
    msg_lines = ["📋 *Prescription Extracted*", ""]
    
    if prescription.doctor_name:
        msg_lines.append(f"👨‍⚕️ Doctor: {prescription.doctor_name}")
    if prescription.date:
        msg_lines.append(f"📅 Date: {prescription.date}")
    
    if hasattr(prescription, 'symptoms') and prescription.symptoms:
        msg_lines.append(f"\n🩺 *Symptoms:* {', '.join(prescription.symptoms)}")
    
    msg_lines.append(f"\n💊 *Medicines ({len(prescription.medicines)}):*")
    
    has_low_confidence = False
    for i, med in enumerate(prescription.medicines, 1):
        # Determine confidence level for this medicine
        med_conf = getattr(med, 'ocr_confidence', None)
        if med_conf is None:
            med_conf = overall_confidence
            
        is_low = med_conf < 0.8
        if is_low:
            has_low_confidence = True
        
        # Build medicine line
        conf_icon = "✅" if not is_low else "⚠️"
        med_line = f"  {i}. {conf_icon} *{med.name}*"
        if getattr(med, 'strength', None):
            med_line += f" ({med.strength})"
        if getattr(med, 'frequency', None):
            med_line += f" — {med.frequency}"
        if getattr(med, 'instructions', None):
            med_line += f"\n      _{med.instructions}_"
        if getattr(med, 'verified_source', None):
            med_line += f"\n      Verified: {med.verified_source}"
        
        msg_lines.append(med_line)
    
    # Add correction section
    msg_lines.append("")
    msg_lines.append("─" * 20)
    
    safety_instructions = [
        "⚠️ *Safety Instructions:*",
        "1. Please verify these results with your *doctor or pharmacist* for absolute safety.",
        "2. If you have already purchased the medicine, please *cross-check the name from the medicine tablet label*.",
        "",
        "---SPLIT---",
        "",
        "To correct a medicine, reply like:",
        '  _"2 Metformin"_ (item number + correct name)',
        "",
        "✅ Once you have confirmed everything is correct, please type *'Verified'* to proceed with Nani's analysis."
    ]
    
    msg_lines.extend(safety_instructions)
    
    return "\n".join(msg_lines)

async def _send_prescription_confirmation(state: AgentState, prescription):
    """
    Sends the verified prescription data to the patient via WhatsApp
    immediately after OCR + verification. Flags low-confidence medicines
    and gives the patient an option to correct names by replying.
    """
    patient_id = state.get("patient_id")
    if not patient_id:
        print("[Prescription Confirm] No patient_id — skipping WhatsApp notification.")
        return
    
    # Fetch WhatsApp number from DB
    whatsapp_number = None
    try:
        async with get_db_connection() as conn:
            result = await conn.fetchrow("SELECT whatsapp_number, first_name FROM users WHERE user_id = $1", patient_id)
            if result:
                whatsapp_number, first_name = result['whatsapp_number'], result['first_name']
            else:
                print(f"[Prescription Confirm] Patient {patient_id} not found in DB.")
                return
    except Exception as e:
        print(f"[Prescription Confirm] DB lookup error: {e}")
        return
    
    if not whatsapp_number:
        print("[Prescription Confirm] No WhatsApp number found.")
        return
    
    message = _format_prescription_message(state, prescription, first_name)
    
    # Send via Twilio
    try:
        from twilio.rest import Client
        
        account_sid = os.getenv("TWILIO_ACCOUNT_SID")
        auth_token = os.getenv("TWILIO_AUTH_TOKEN")
        from_number = os.getenv("TWILIO_PHONE_NUMBER", "+14155238886")
        
        if not account_sid or not auth_token:
            print(f"[Prescription Confirm] Twilio not configured.")
        else:
            client = Client(account_sid, auth_token)
            
            to_num = whatsapp_number if whatsapp_number.startswith("whatsapp:") else f"whatsapp:{whatsapp_number}"
            from_num = from_number if from_number.startswith("whatsapp:") else f"whatsapp:{from_number}"
            
            # Chunk if too long (Twilio 1600 char limit)
            chunk_size = 1500
            chunks = [message[i:i+chunk_size] for i in range(0, len(message), chunk_size)]
            
            for chunk in chunks:
                client.messages.create(body=chunk, from_=from_num, to=to_num)
            
            print(f"[Prescription Confirm] ✅ Sent to {whatsapp_number} — {len(prescription.medicines)} medicines")
        
    except Exception as e:
        logger.error(f"[Prescription Confirm] Twilio send failed: {e}")
        print(f"[Prescription Confirm] ⚠️ Twilio error: {e}. Continuing pipeline.")
        
    return message
