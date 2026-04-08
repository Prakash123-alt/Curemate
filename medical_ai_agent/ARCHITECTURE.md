# Medical AI Agent: Architecture Overview

The **Medical AI Agent** is a sophisticated, multi-layered reasoning engine built using the **LangGraph** framework. It is designed to act as a highly reliable, culturally resonant, and safe medical logic core. It processes unstructured prescription data, grounds its reasoning in real medical guidelines, and outputs WhatsApp-friendly, safety-verified advice.

## High-Level Workflow (LangGraph)

The system is structured as a directed acyclic graph (DAG), where the state (`AgentState`) flows sequentially through 5 distinct functional layers.

```text
==================================================================================
           [ INPUT: WhatsApp Message (Twilio Webhook via FastAPI) ]
==================================================================================
                                    │
                                    ▼
+--------------------------------------------------------------------------------+
|                        PRE-PROCESSING: MEMORY LAYER                            |
|                                                                                |
|  0. Input Handling (`api.py`)                                                  |
|     ├─► Resolves `user_id` and `session_id` in SQLite                          |
|     ├─► Writes incoming message to `chat_history` table                        |
|     └─► Fetches last 10 messages (Short-Term Episodic Memory)                  |
+-----------------------------------│--------------------------------------------+
                                    ▼
+--------------------------------------------------------------------------------+
|                     LAYER 1: INGESTION & VERIFICATION                          |
|                                                                                |
|  1. OCR (Gemini 2.5 Flash)                                                     |
|     Extracts text to Pydantic Schema (doctor, date, symptoms, medicines)       |
|                                   │                                          |
|                                   ▼                                          |
|  2. Verification Loop (Levenshtein Fuzzy Match)                                |
|     Checks extracted medicines against:                                        |
|       ├─► SQLite (medical.db) : 256,000+ 1mg Kaggle dataset medicines        |
|       └─► Serper API (Fallback) : Google Search for rare drugs               |
+-----------------------------------│--------------------------------------------+
                                    ▼
+--------------------------------------------------------------------------------+
|                          LAYER 2: CLINICAL BRAIN                                 |
|                                                                                  |
|  3. Context Retrieval                                                            |
|     ├─► Local DB (SQLite): Fetches Patient History (HTN, Diabetes)             |
|     └─► Semantic Memory (ChromaDB + SQLite): Fetches long-term extracted facts |
|                                   │                                            |
|                                   ▼                                            |
|  4. AIIMS RAG Protocol                                                           |
|     ├─► Queries ChromaDB (Local Vector Store)                                  |
|     └─► Retrieves top matching AIIMS Guidelines chunks                         |
|                                   │                                            |
|                                   ▼                                            |
|  5. Clinical Reasoning (DeepSeek-R1)                                             |
|     Evaluates medicines, history, memories, and guidelines via CoT.              |
|     Outputs strict JSON ClinicalAssessment (Risks, Red Flags, Triage)            |
+-----------------------------------│--------------------------------------------+
                                    ▼
+--------------------------------------------------------------------------------+
|                        LAYER 3 & 4: COMMUNICATOR                               |
|                                                                                |
|  6. Persona Mapping (Gemini 2.5 Flash)                                         |
|     Translates DeepSeek's logic + Chat History into a warm, WhatsApp-friendly  |
|     "Sister Nani" message.                                                     |
+-----------------------------------│--------------------------------------------+
                                    ▼
+--------------------------------------------------------------------------------+
|                        LAYER 5: SAFETY SENTINEL                                |
|                                                                                |
|  7. Reflexion Check (Gemini 2.5 Flash)                                         |
|     Blindly compares the generated message against the DeepSeek logic.         |
|                                                                                |
|  8. HITL (Human-in-the-Loop) Pause                                             |
|     Pauses pipeline for pharmacists if OCR confidence < 80%.                   |
+--------------------------------------------------------------------------------+
                                    │
                                    ▼
==================================================================================
           [ OUTPUT: Twilio Message Out -> User's WhatsApp ]
==================================================================================
                                    │
                                    ▼
+--------------------------------------------------------------------------------+
|                        POST-PROCESSING: MEMORY EXTRACTION                      |
|                                                                                |
|  9. Semantic Extractor (`memory_manager.py`)                                   |
|     ├─► Gemini reads background session `chat_history`                         |
|     ├─► Extracts permanent facts (allergies, preferences, family)              |
|     └─► Indexes new facts into ChromaDB `semantic_memory` for future RAG       |
+--------------------------------------------------------------------------------+
```

---

## Detailed Layer Breakdown

### Layer 1: Ingestion & Verification Engine ("The Eyes")
This layer is responsible for converting unstructured data (e.g., images) into strictly structured, machine-readable JSON schemas.

**1. OCR & Extraction (`ocr_extraction_node`)**
*   **Model:** `gemini-2.5-flash` natively handles multimodal image-to-text.
*   **Structure:** We force the LLM to map its output to a rigid **Pydantic schema** (`PrescriptionExtraction`), explicitly extracting:
    *   Doctor Name & Date
    *   Target Symptoms
    *   List of Medicines (Name, Strength, Frequency, Instructions)
*   **Anti-Hallucination:** A prompt-engineered strict rule forces the model to flag the `uncertain: true` state instead of guessing at illegible handwriting.

**2. Verification Loop (`verification_loop_node`)**
*   **Levenshtein Fuzzy Matching:** Extracted medicines are compared against a local **SQLite Database** loaded with over **256,000 real-world medicines** from Kaggle's 1mg dataset.
*   **Correction Engine:** Using the `thefuzz` library, phonetically similar but incorrectly extracted strings (e.g., *"Anthalind"*) are matched to their true names (*"Asthalin"*) if the token-sort-ratio exceeds 85%.
*   **External Search:** If a drug isn't found locally, the system falls back to the **Serper API** to fetch ground-truth spellings via Google Search.

---

### Layer 2: The Clinical Brain ("The Core")
This is the central reasoning hub where raw data meets historical context and standard medical guidelines to evaluate risk.

**3. Context Retrieval (`context_retrieval_node`)**
*   Queries the **SQLite** `patients` table using the `patient_id` to dynamically inject historical conditions (e.g., T2DM, Hypertension) and drug allergies into the active memory trace.

**4. AIIMS Guidelines RAG (`aiims_rag_node`)**
*   **Vector DB:** Leverages **ChromaDB**, loaded via `PyMuPDFLoader` and `RecursiveCharacterTextSplitter` with over 1,200 chunks of the official **AIIMS Standard Treatment Guidelines PDF**.
*   **Semantic Search:** Generates a unified search string containing the patient's symptoms, currently prescribed medicines, and chronic conditions to retrieve the top $k$ most relevant AIIMS protocols.

**5. DeepSeek-R1 Reasoning (`reasoning_node`)**
*   **Model:** `deepseek-reasoner` via the official API endpoint.
*   **Chain-of-Thought:** Processes the verified medications, patient history, and RAG guidelines using DeepSeek's internal reasoning logic.
*   **JSON Enforcement:** Uses a `JsonOutputParser` to ensure the complex clinical thought process maps strictly to the `ClinicalAssessment` schema, categorizing risks, summaries, triage steps, and **red flags** (emergencies).

---

### Layer 3: The Communicator ("The Voice")
This layer maps dense, technical clinical assessments into empathetic, user-friendly language.

**6. Persona Mapping (`persona_node`)**
*   **Model:** `gemini-2.5-flash`.
*   **Context:** Ingests the `chat_history` buffer to maintain immediate conversational awareness.
*   **Persona:** "Sister Nani" — engineered to be culturally resonant, warm, yet slightly strict regarding medical adherence.
*   **Formatting:** Forces outputs into a WhatsApp-friendly format using emojis, bolding, and bulleted lists.

---

### Layer 4: Data Layer & Persistence
The foundation keeping the execution grounded in factual truth rather than LLM memory.

*   **Relational Storage (SQLite):**
    *   `medical.db`: Houses structured tabular data. Ensures O(1) or O(log n) lookups for patient metadata, `medicines_master` exact/fuzzy drug title matching, and the `chat_history` table for Short-Term Episodic Memory.
*   **Vector Storage (ChromaDB):**
    *   `aiims_guidelines`: Houses high-dimensional float embeddings representing the AIIMS standard treatment protocols.
    *   `semantic_memory`: The Long-Term Memory collection where `memory_manager.py` auto-deposits critical facts extracted from user chat logs for future recall.

---

### Layer 5: Advanced Safety Guardrails
Given the medical context, AI hallucinations can be fatal. This layer acts as a definitive fail-safe.

**7. Reflexion Check (`reflexion_check_node`)**
*   **Mechanism:** A distinct `gemini-2.5-flash` call acts as an independent auditor.
*   **Function:** It takes the *original DeepSeek logic assessment* and compares it blindly against the *generated WhatsApp message*. It parses whether the persona missed any critical warnings, skipped mandatory citations, or failed to emphasize a Red Flag.
*   **Self-Healing:** If it detects a failure, it returns a rewritten message fixing the missing gaps.

**8. Human-in-the-Loop (HITL)**
*   If the OCR engine flags `uncertain: True` on the initial image pass, or confidence falls below an 80% threshold, LangGraph's internal routing interrupts execution, pausing the pipeline until a human pharmacist can manually verify the extracted JSON string.

---

## State Management (`AgentState`)
LangGraph relies on a constantly mutating `TypedDict` state passed universally to every node. 

The `AgentState` contains:
*   `image_path`: The input image (WhatsApp media).
*   `patient_id`: Identifying string for Context Retrieval.
*   `session_id`: Current 24h conversation context string.
*   `chat_history`: Last N messages for Short-Term Memory injection.
*   `long_term_memories`: String of permanent facts from ChromaDB.
*   `extracted_prescription`: Output of Layer 1.
*   `patient_context`: Output of SQLite static Context Retrieval.
*   `retrieved_guidelines`: Output of AIIMS ChromaDB collection.
*   `clinical_assessment`: Output of DeepSeek CoT reasoning.
*   `final_message`: Output of Communicator.
*   `needs_human_review`: Boolean flag to trigger HITL.
*   `errors`: Active array tracking exceptions for retry loops.


The exact input fed to the model in our last test run was structured as follows:

In 

main.py
, **we started the LangGraph execution with this initial state:**

python
initial_state = {
    "image_path": "mock_prescription_img_id_948.jpg",
    "patient_id": "PT-77291"
}
Because we haven't connected a real frontend UI to upload an actual image yet, the Ingestion Node (

nodes/ingestion.py
) mocked the results of what Gemini OCR would have extracted from that fake image. It returned this exact Pydantic format:

json
{
  "doctor_name": "Dr. Smith",
  "date": "2026-02-20",
  "symptoms": ["Cough", "Fever"],
  "medicines": [
    {
      "name": "Anthalind", 
      "strength": "100mg", 
      "frequency": "1-0-1", 
      "instructions": "After meals"
    }
  ],
  "uncertain": false
}
Additionally, because we passed "patient_id": "PT-77291", the Clinical Brain reached into our SQLite database (medical.db) and injected the following real patient context to the reasoning engine:

Name: Rahul Sharma
Chronic Conditions: Type 2 Diabetes Mellitus (T2DM), Hypertension (HTN)
Allergies: Penicillin
To summarize the entire flow of that input:

The agent saw the misspelled drug "Anthalind".
It fuzzy-matched it against the Kaggle dataset in SQLite and auto-corrected it to the real drug "Asthalin".
It pulled the AIIMS guidelines for Cough/Fever from ChromaDB.
It saw the patient had Hypertension and Diabetes.
DeepSeek analyzed all of this and warned that Asthalin (a bronchodilator) can increase heart rate, which is a risk for Hypertension patients!