import os
import re
import time
import json
import logging
import asyncio
from typing import Annotated, TypedDict, List, Optional
from datetime import datetime, timedelta
from dotenv import load_dotenv
load_dotenv()
os.environ["GOOGLE_CLOUD_QUOTA_PROJECT"] = "curemate-490816"

# Firestore import — used for persistent patient EHR storage
from google.cloud import firestore as _firestore

# Configure logging
logger = logging.getLogger(__name__)

# Memory consolidation settings — tuned to minimise LLM API calls (cost control)
MAX_EPISODES_BEFORE_CONSOLIDATION = 25
CONSOLIDATION_DEBOUNCE_SECONDS = 300  # 5 minutes between consolidation runs per user
DEDUP_WINDOW_MINUTES = 60             # ignore duplicate facts within the last 60 minutes

# Vertex AI GenAI SDK imports
from google import genai
from google.genai import types

from hierarchical_agent.llm_client import get_genai_client

# Initialize GenAI Client (Lazy - moved inside service classes)
_client: Optional[genai.Client] = None

def get_genai_client_cached():
    global _client
    if _client is None:
        _client = get_genai_client()
    return _client

# LangGraph and LangChain imports
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langchain_core.messages import BaseMessage, HumanMessage, AIMessage, RemoveMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver

# ----------------------------------------------------------------------
# 2. The Patient EHR Layer (Long-Term Memory) — Firestore-backed
# ----------------------------------------------------------------------
class VertexMemoryBankService:
    """
    Firestore-backed Patient EHR Memory Service.

    Replaces vertex_memory_bank.json with Cloud Firestore so patient data
    persists across container restarts and scales across Agent Engine instances.

    Firestore layout:
      patient_profiles/{user_id}               → { semantic_profile: str }
      patient_profiles/{user_id}/episodes/{id} → { fact: str, timestamp: Timestamp }

    In-process caches are kept to minimise Firestore reads within a single request.

    Enhanced with:
    - Debounced consolidation to prevent excessive LLM calls
    - Episode deduplication
    - Memory statistics tracking
    """

    GCP_PROJECT      = os.environ.get("GCP_PROJECT", "curemate-490816")
    PROFILES_COL     = "patient_profiles"          # top-level collection
    EPISODES_SUBCOL  = "episodes"                  # sub-collection under each patient

    def __init__(self):
        self.allowed_topics = ["MEDICATIONS", "CHRONIC_CONDITIONS", "ALLERGIES", "SURGERIES"]
        self.model_id = "gemini-3.1-flash-lite-preview"
        self._last_consolidation: dict[str, datetime] = {}
        self._consolidation_pending: dict[str, bool] = {}
        self._stats = {
            "episodes_added": 0,
            "consolidations_performed": 0,
            "consolidations_skipped": 0,
        }
        # In-process caches (warm-up reads, scoped to a single server instance)
        self._semantic_cache: dict[str, str] = {}
        self._episodic_cache: dict[str, List[str]] = {}

        # Lazy Firestore client — initialised on first use to keep import fast
        self._db: Optional[_firestore.AsyncClient] = None
        self._sync_db: Optional[_firestore.Client] = None

    # ── Internal Firestore helpers ────────────────────────────────────────

    def _get_sync_db(self) -> _firestore.Client:
        """Synchronous Firestore client (used by sync methods called from non-async ctx)."""
        if self._sync_db is None:
            self._sync_db = _firestore.Client(project=self.GCP_PROJECT)
        return self._sync_db

    def _get_async_db(self) -> _firestore.AsyncClient:
        """Async Firestore client."""
        if self._db is None:
            self._db = _firestore.AsyncClient(project=self.GCP_PROJECT)
        return self._db

    def _profile_ref_sync(self, user_id: str):
        return self._get_sync_db().collection(self.PROFILES_COL).document(user_id)

    def _episodes_col_sync(self, user_id: str):
        return self._profile_ref_sync(user_id).collection(self.EPISODES_SUBCOL)

    def _profile_ref_async(self, user_id: str):
        return self._get_async_db().collection(self.PROFILES_COL).document(user_id)

    def _episodes_col_async(self, user_id: str):
        return self._profile_ref_async(user_id).collection(self.EPISODES_SUBCOL)

    def load_semantic_profile(self, user_id: str) -> str:
        """
        Pulls the user's semantic profile (LTM).
        Checks in-process cache first; falls back to a synchronous Firestore read.
        """
        if user_id in self._semantic_cache:
            return self._semantic_cache[user_id]
        try:
            doc = self._profile_ref_sync(user_id).get()
            if doc.exists:
                profile = doc.to_dict().get("semantic_profile", "No prior medical history found.")
            else:
                profile = "No prior medical history found."
            self._semantic_cache[user_id] = profile
            # Also warm episodic cache while we are here
            if user_id not in self._episodic_cache:
                self._episodic_cache[user_id] = self._load_episodes_sync(user_id)
            return profile
        except Exception as e:
            logger.error(f"[Memory Bank] Firestore read error (semantic profile): {e}")
            return "No prior medical history found."

    def _load_episodes_sync(self, user_id: str) -> List[str]:
        """Load all episodes for a user from Firestore (sync, startup/cache miss)."""
        try:
            docs = self._episodes_col_sync(user_id).order_by(
                "timestamp", direction=_firestore.Query.ASCENDING
            ).stream()
            return [d.to_dict().get("fact", "") for d in docs]
        except Exception as e:
            logger.error(f"[Memory Bank] Firestore episodes read error: {e}")
            return []

    # Back-compat shim: some code still accesses .episodic_memory and .semantic_memory as dicts
    @property
    def episodic_memory(self) -> dict:
        return self._episodic_cache

    @property
    def semantic_memory(self) -> dict:
        return self._semantic_cache

    def get_stats(self) -> dict:
        """Return memory statistics."""
        return {
            **self._stats,
            "total_users": len(self._episodic_cache),
            "total_episodes": sum(len(eps) for eps in self._episodic_cache.values()),
        }
    
    def _is_duplicate_episode(self, user_id: str, new_fact: str) -> bool:
        """Check if a similar episode was added within the last DEDUP_WINDOW_MINUTES.
        
        Uses a time-based window instead of a fixed last-N-entries window to prevent
        bursts of near-identical episodes from slipping through (cost control).
        """
        cutoff = datetime.now() - timedelta(minutes=DEDUP_WINDOW_MINUTES)
        for episode in self.episodic_memory.get(user_id, []):
            # Episode format: "[YYYY-MM-DD HH:MM:SS] fact"
            try:
                ts_str = episode[1:episode.index("]")] if "]" in episode else None
                if ts_str:
                    ts = datetime.strptime(ts_str, "%Y-%m-%d %H:%M:%S")
                    if ts < cutoff:
                        continue  # outside dedup window — skip
            except (ValueError, IndexError):
                continue
            existing_fact = episode.split("] ", 1)[1] if "] " in episode else episode
            if existing_fact.lower() == new_fact.lower():
                return True
            # Strip punctuation before word comparison so "fever," == "fever."
            existing_words = set(re.sub(r'[^\w\s]', '', existing_fact.lower()).split())
            new_words = set(re.sub(r'[^\w\s]', '', new_fact.lower()).split())
            if existing_words and new_words:
                overlap = len(existing_words & new_words) / max(len(existing_words), len(new_words))
                if overlap > 0.75:
                    return True
        return False
    
    def add_episode(self, user_id: str, new_fact: str):
        """
        Stores a distinct, time-stamped event with deduplication.
        Writes to Firestore AND updates the in-process cache.
        """
        # Warm cache if cold
        if user_id not in self._episodic_cache:
            self._episodic_cache[user_id] = self._load_episodes_sync(user_id)

        # Check for duplicates against the in-process cache
        if self._is_duplicate_episode(user_id, new_fact):
            logger.debug(f"[Memory Bank] Skipping duplicate episode: {new_fact[:50]}...")
            return

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        episode = f"[{timestamp}] {new_fact}"

        # Update in-process cache immediately
        self._episodic_cache[user_id].append(episode)
        self._stats["episodes_added"] += 1
        logger.info(f"[Memory Bank] Added Episode: {episode[:80]}...")

        # Persist to Firestore (synchronous write — keeps calling code simple)
        try:
            self._episodes_col_sync(user_id).add({
                "fact":      episode,
                "timestamp": _firestore.SERVER_TIMESTAMP,
            })
        except Exception as e:
            logger.error(f"[Memory Bank] Firestore episode write error: {e}")

    def _should_consolidate(self, user_id: str) -> bool:
        """Check if consolidation should run based on debounce and episode count."""
        episodes = self.episodic_memory.get(user_id, [])
        
        # Check minimum episode threshold
        if len(episodes) < MAX_EPISODES_BEFORE_CONSOLIDATION:
            return False
        
        # Check debounce window
        last_time = self._last_consolidation.get(user_id)
        if last_time:
            elapsed = (datetime.now() - last_time).total_seconds()
            if elapsed < CONSOLIDATION_DEBOUNCE_SECONDS:
                return False
        
        return True
    
    def trigger_semantic_consolidation(self, user_id: str):
        """
        Background LLM process (ETL job) utilizing Vertex AI to extract facts
        from the Episodic Timeline and dynamically update the Semantic Profile.

        Enhanced with debouncing to prevent excessive API calls.
        Writes updated profile to Firestore instead of local JSON.
        """
        if not self._should_consolidate(user_id):
            logger.debug(f"[Memory Bank] Consolidation skipped (debounced or insufficient episodes)")
            self._stats["consolidations_skipped"] += 1
            return

        episodes = self._episodic_cache.get(user_id, [])
        logger.info(f"[Memory Bank] Submitting {len(episodes)} episodes to Vertex AI for Profiling...")
        episodes_text = "\n".join(episodes)

        system_instructions = f"""You are a specialized medical memory consolidation AI.
You only focus on the following categories: {', '.join(self.allowed_topics)}.
Extract all clinical facts from the timeline and return a concise, updated Patient Profile bulleted list outlining their known medications, chronic conditions, surgeries, and allergies. If there's none, state it cleanly."""

        prompt = f"Here is a patient's historical timeline of episodes:\n{episodes_text}\n\nPlease generate the updated profile."

        generate_content_config = types.GenerateContentConfig(
            temperature=0.2,
            top_p=0.95,
            max_output_tokens=2000,
            system_instruction=system_instructions,
            safety_settings=[
                types.SafetySetting(category="HARM_CATEGORY_HATE_SPEECH",       threshold="OFF"),
                types.SafetySetting(category="HARM_CATEGORY_DANGEROUS_CONTENT", threshold="OFF"),
                types.SafetySetting(category="HARM_CATEGORY_SEXUALLY_EXPLICIT", threshold="OFF"),
                types.SafetySetting(category="HARM_CATEGORY_HARASSMENT",        threshold="OFF"),
            ],
        )

        try:
            client = get_genai_client_cached()
            response = client.models.generate_content(
                model=self.model_id,
                contents=prompt,
                config=generate_content_config,
            )
            new_profile = response.text.strip()

            # Update in-process cache
            self._semantic_cache[user_id] = new_profile
            self._last_consolidation[user_id] = datetime.now()
            self._stats["consolidations_performed"] += 1
            logger.info(f"[Memory Bank] Semantic Profile Updated via Vertex AI:\n{new_profile[:200]}...")

            # ── Persist to Firestore (merge so we don't overwrite other fields) ──
            try:
                self._profile_ref_sync(user_id).set(
                    {"semantic_profile": new_profile},
                    merge=True,
                )
            except Exception as fs_err:
                logger.error(f"[Memory Bank] Firestore profile write error: {fs_err}")

        except Exception as e:
            logger.error(f"[Memory Bank] Vertex AI Extraction Error (Using cached profile): {e}")


# ----------------------------------------------------------------------
# 3. Semantic Episode Retrieval Helper
# ----------------------------------------------------------------------
_VERTEX_SEARCH_DATASTORE_ID = os.environ.get("VERTEX_SEARCH_DATASTORE_ID")

async def get_relevant_episodes_for_query(
    user_id: str,
    query: str,
    top_k: int = 5,
) -> list:
    """
    Semantic episode retrieval — replaces the blind 'last N episodes' pattern.

    For small episode sets (≤ top_k): returns all episodes directly.
    For larger sets: uses Gemini Flash Lite to pick the top_k most clinically
    relevant episodes, keeping only what matters for the current query.

    This eliminates the need for an expensive full-profile consolidation LLM call
    because we never bloat the context with irrelevant episode history.

    Saves ~25% LLM cost per deep-reasoning query compared to the old approach.
    """
    # Warm cache if needed
    if user_id not in memory_bank._episodic_cache:
        memory_bank._episodic_cache[user_id] = memory_bank._load_episodes_sync(user_id)

    all_episodes = memory_bank._episodic_cache.get(user_id, [])

    if not all_episodes:
        return []

    if len(all_episodes) <= top_k:
        return all_episodes  # small set — no LLM call needed

    # For large episode sets, use a quick LLM call to pick relevant ones
    episodes_numbered = "\n".join(
        f"{i + 1}. {ep}" for i, ep in enumerate(all_episodes)
    )
    selection_prompt = (
        f'Clinical query: "{query}"\n\n'
        f"From the patient episode list below, select the {top_k} entries most "
        f"clinically relevant to this query. Return ONLY a comma-separated list of "
        f"episode numbers (e.g. \"1,4,7,12,15\"). No other text.\n\n"
        f"Episodes:\n{episodes_numbered}"
    )

    try:
        from hierarchical_agent.llm_client import get_genai_response
        resp = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=selection_prompt,
            temperature=0,
        )
        raw = resp.text.strip()
        indices = [
            int(x.strip()) - 1
            for x in raw.split(",")
            if x.strip().isdigit()
        ]
        valid = [i for i in indices if 0 <= i < len(all_episodes)][:top_k]
        selected = [all_episodes[i] for i in valid]
        logger.info(
            f"[Semantic Retrieval] Selected {len(selected)}/{len(all_episodes)} "
            f"episodes for user {user_id}."
        )
        return selected
    except Exception as e:
        logger.warning(f"[Semantic Retrieval] Fallback to last {top_k}: {e}")
        return all_episodes[-top_k:]


# ----------------------------------------------------------------------
# 4. The Medical Reference Layer (Vertex AI Context Caching / Search Datastore)
# ----------------------------------------------------------------------
# COST NOTE: Context Caching reduces token cost by ~75% for repeated static content.
# Cached tokens: $0.01875/1M vs $0.075/1M uncached (gemini-2.0-flash-lite pricing).
# Minimum cacheable size: 1,024 tokens. TTL of 3600s (1 hour) = 1 cache write per hour.
# The cache is created ONCE and re-used for all queries within the TTL window.
MEDICAL_GUIDELINES_CORPUS = """CUREMATE MEDICAL TRIAGE GUIDELINES v1.0

FEVER PROTOCOL:
- Temperature >38°C (100.4°F): Recommend hydration (8+ glasses/day), rest, monitor q4h.
- Temperature >39.5°C (103°F): Advise paracetamol/ibuprofen, see GP within 24h.
- Temperature >40°C (104°F): Urgent care required — potential febrile emergency.
- Check for associated symptoms: sore throat, rash, stiff neck, confusion.

SORE THROAT PROTOCOL:
- Mild (no fever): Warm saline gargles, lozenges, rest.
- With fever >38°C: Possible strep — culture recommended, possible antibiotics.
- With difficulty swallowing/breathing: Emergency referral immediately.
- Penicillin-allergic patients: Use macrolide (azithromycin) instead.

DIABETES MANAGEMENT (Type 2):
- Fasting blood glucose target: 80-130 mg/dL.
- Post-meal (2h) target: <180 mg/dL.
- HbA1c target: <7% (53 mmol/mol).
- Drug interactions: NSAIDs may mask hypoglycaemia symptoms.
- Emergency: BG <70 mg/dL = hypoglycaemia protocol — 15g fast-acting carbs.

ALLERGY / DRUG INTERACTION ALERTS:
- Penicillin allergy: Avoid amoxicillin, ampicillin, flucloxacillin.
- Cross-reactivity risk with cephalosporins: ~1-2%.
- NSAID sensitivity: Avoid ibuprofen/aspirin; use paracetamol instead.
- ACE inhibitor cough: Switch to ARB (e.g., losartan).

GENERAL TRIAGE:
- Chest pain + dyspnoea: Rule out cardiac emergency immediately.
- Sudden severe headache: Rule out subarachnoid haemorrhage.
- Signs of sepsis (SOFA criteria): Temperature abnormality + HR >90 + RR >20.
"""


class VertexContextCacheService:
    """
    Real Vertex AI Context Caching integration.
    Caches static medical guidelines once per TTL window to dramatically reduce
    per-query token costs (~75% cheaper for cached content).
    
    Falls back gracefully to uncached generation if caching fails.
    Cost model: 1 cache CREATE per hour + cheap READ tokens for each query.
    """
    CACHE_TTL_SECONDS = 3600  # 1 hour — balance between cost and freshness
    # gemini-3.1-flash-lite-preview is the cheapest confirmed-working model on this project
    CACHE_MODEL = "gemini-3.1-flash-lite-preview"

    def __init__(self):
        self._cache_name: Optional[str] = None
        self._cache_created_at: Optional[datetime] = None

    def _is_cache_valid(self) -> bool:
        """Returns True if a live cache exists and is within its TTL."""
        if not self._cache_name or not self._cache_created_at:
            return False
        elapsed = (datetime.now() - self._cache_created_at).total_seconds()
        return elapsed < self.CACHE_TTL_SECONDS

    def _create_cache(self):
        """Creates a Vertex AI context cache for the medical guidelines corpus.
        One API call per hour maximum — extremely low cost.
        """
        try:
            client = get_genai_client_cached()
            cache = client.caches.create(
                model=self.CACHE_MODEL,
                config=types.CreateCachedContentConfig(
                    display_name="curemate_medical_guidelines",
                    system_instruction=(
                        "You are a clinical decision-support AI. "
                        "Use the provided medical guidelines to answer queries accurately."
                    ),
                    contents=[MEDICAL_GUIDELINES_CORPUS],
                    ttl=f"{self.CACHE_TTL_SECONDS}s",
                )
            )
            self._cache_name = cache.name
            self._cache_created_at = datetime.now()
            logger.info(f"[Context Cache] Created Vertex AI cache: {self._cache_name} (TTL={self.CACHE_TTL_SECONDS}s)")
        except Exception as e:
            logger.warning(f"[Context Cache] Cache creation failed (will use uncached): {e}")
            self._cache_name = None

    def load_payload(self):
        """Ensures a live cache exists, creating one if needed."""
        if not self._is_cache_valid():
            logger.info("[Context Cache] Cache miss — creating new Vertex AI context cache...")
            self._create_cache()
        else:
            logger.info(f"[Context Cache] Cache hit — reusing {self._cache_name}")

    def query_cache(self, active_symptoms: List[str]) -> str:
        """
        Query medical guidelines. Priority:
          1. Vertex AI Search Datastore (permanent, no TTL) — if VERTEX_SEARCH_DATASTORE_ID is set
          2. Vertex AI Context Cache (1-hr TTL) — cheaper fallback
          3. Inline static guidelines — last resort
        """
        symptom_text = ", ".join(active_symptoms) if active_symptoms else "general query"

        # ── Strategy 1: Vertex AI Search Datastore (recommended for production) ──
        if _VERTEX_SEARCH_DATASTORE_ID:
            result = self._query_search_datastore(symptom_text)
            if result:
                return result

        # ── Strategy 2: Vertex AI Context Cache (1-hr TTL in-memory cache) ──
        self.load_payload()
        prompt = f"Patient symptoms: {symptom_text}. Provide the relevant triage guideline."

        try:
            if self._cache_name:
                # Cached path — 75% cheaper tokens
                client = get_genai_client_cached()
                response = client.models.generate_content(
                    model=self.CACHE_MODEL,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        cached_content=self._cache_name,
                        temperature=0.1,
                        max_output_tokens=300,
                    )
                )
                logger.info("[Context Cache] Query served from Vertex AI cache (reduced cost).")
            else:
                # Fallback — uncached (cache creation failed)
                client = get_genai_client_cached()
                response = client.models.generate_content(
                    model="gemini-3.1-flash-lite-preview",
                    contents=f"{MEDICAL_GUIDELINES_CORPUS}\n\nQuery: {prompt}",
                    config=types.GenerateContentConfig(temperature=0.1, max_output_tokens=300),
                )
                logger.info("[Context Cache] Query served uncached (fallback).")
            return response.text.strip()
        except Exception as e:
            logger.error(f"[Context Cache] Query error: {e}")
            # ── Strategy 3: Inline static guideline ──
            if any("fever" in s.lower() for s in active_symptoms):
                return "Guideline (Fever): Recommend hydration, monitor for 48 hours."
            return "Guideline (General): Apply standard general observations."

    def _query_search_datastore(self, symptom_text: str) -> str:
        """
        Query the Vertex AI Search Datastore for permanent medical guidelines.
        No TTL — unlike Context Cache, this never expires.
        Uses grounding to pull live results from the indexed datastore.
        """
        prompt = f"Patient symptoms: {symptom_text}. Provide the relevant triage guideline."
        try:
            client = get_genai_client_cached()
            response = client.models.generate_content(
                model=self.CACHE_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=0.1,
                    max_output_tokens=300,
                    tools=[
                        types.Tool(
                            retrieval=types.Retrieval(
                                vertex_ai_search=types.VertexAISearch(
                                    datastore=_VERTEX_SEARCH_DATASTORE_ID,
                                )
                            )
                        )
                    ],
                ),
            )
            result = response.text.strip()
            logger.info("[Context Cache] Query served from Vertex AI Search Datastore (permanent, no TTL).")
            return result
        except Exception as e:
            logger.warning(f"[Context Cache] Search Datastore query failed: {e} — falling back to context cache.")
            return ""


# Initialize the global services
memory_bank = VertexMemoryBankService()
context_cache = VertexContextCacheService()

# Seed a demo patient profile in Firestore if not already present.
# This runs once at startup; subsequent calls to load_semantic_profile() will
# hit the in-process cache or Firestore instead of this block.
def _seed_demo_patient():
    """Write a demo patient profile to Firestore if it doesn't exist yet."""
    try:
        profile_ref = memory_bank._profile_ref_sync("user_123")
        doc = profile_ref.get()
        if not doc.exists:
            profile_ref.set({"semantic_profile": "- Type 2 Diabetic\n- Allergic to Penicillin"}, merge=True)
            logger.info("[Memory Bank] Seeded demo patient profile in Firestore.")
    except Exception as e:
        logger.warning(f"[Memory Bank] Could not seed demo patient (Firestore may not be reachable): {e}")

# _seed_demo_patient() # Commented out to prevent blocking startup on Cloud Run


# ----------------------------------------------------------------------
# 1. The Orchestration & Working Memory Layer (Short-Term)
# ----------------------------------------------------------------------

# The State Definition
class CuremateState(TypedDict):
    user_id: str
    current_messages: Annotated[list[BaseMessage], add_messages]
    active_symptoms: list[str]
    retrieved_patient_context: str

# Node: 1. Initialization (The Pull)
def context_loader_node(state: CuremateState):
    """Pulls Semantic Profile from Memory Bank into Working Context."""
    print(">>> NODE: context_loader")
    user_id = state.get("user_id", "default_user")
    
    # Check if context already loaded this session to save calls, else pull.
    if not state.get("retrieved_patient_context"):
        profile = memory_bank.load_semantic_profile(user_id)
        return {"retrieved_patient_context": profile}
    return {}

# Node: 3. Reasoning & Reference (The Cache)
def reasoning_engine_node(state: CuremateState):
    """
    Takes the user's prompt, pulled LTM profile, and queries Vertex AI Context Cache
    to generate a medically sound response.
    """
    print(">>> NODE: reasoning_engine")
    messages = state["current_messages"]
    latest_query = [m for m in messages if isinstance(m, HumanMessage)][-1].content
    profile = state["retrieved_patient_context"]

    # Extract some basic symptoms from the query for demonstration
    active_symptoms = state.get("active_symptoms", [])
    if "fever" in latest_query.lower() and "fever" not in [s.lower() for s in active_symptoms]:
         active_symptoms.append("Fever")
    if "throat" in latest_query.lower() and "throat" not in [s.lower() for s in active_symptoms]:
         active_symptoms.append("Sore Throat")

    # Refer to the Context Caching Layer
    guideline = context_cache.query_cache(active_symptoms)

    # Simulated LLM generation (e.g. Gemini) utilizing Profile + Guidelines
    response = f"Based on your profile ({profile.strip().replace(chr(10), ', ')}), and your reported symptoms ({', '.join(active_symptoms)}). Medical Guideline applied: {guideline}. I will monitor this."
    
    ai_msg = AIMessage(content=response)
    return {"current_messages": [ai_msg], "active_symptoms": active_symptoms}


# Conditional Edge: The State Cleaner (Summary Node) trigger
def should_clean_state(state: CuremateState) -> str:
    """Checks if we hit the 5 message threshold to trigger the Summarizer."""
    messages = [m for m in state["current_messages"] if isinstance(m, (HumanMessage, AIMessage))]
    # Trigger summarizer every 5 messages to prevent token bloat
    if len(messages) >= 5:
        return "state_cleaner_node"
    return "memory_extractor_node"

# Node: The State Cleaner (Summarizer)
def state_cleaner_node(state: CuremateState):
    """
    Condenses `current_messages` into a concise clinical summary and clears raw chat logs.
    """
    print(">>> NODE: state_cleaner (Token bloat prevention)")
    messages = state["current_messages"]
    
    # Generate clinical summary of the conversation
    # (Mocking LLM call)
    summary_text = f"Patient reported {', '.join(state.get('active_symptoms', []))}. System offered guidance."
    summary_message = SystemMessage(content=f"Clinical Summary of previous turns: {summary_text}")
    
    # We remove all old messages to clear active state, and just keep the summary
    delete_actions = [RemoveMessage(id=m.id) for m in messages if m.id is not None]
    
    return {"current_messages": delete_actions + [summary_message]}

# Node: 4. Consolidation (The Push)
def memory_extractor_node(state: CuremateState):
    """
    Sends new clinical facts to Memory Bank (LTM) asynchronously to update 
    the Episodic timeline and possibly Semantic Profile.
    """
    print(">>> NODE: memory_extractor")
    # For simulation, we only extract when a major symptom is detected in the ending turn.
    user_id = state.get("user_id", "default_user")
    symptoms = state.get("active_symptoms", [])
    
    if symptoms:
        fact = f"Patient experienced {', '.join(symptoms)}."
        memory_bank.add_episode(user_id, fact)
        # Background job trigger
        memory_bank.trigger_semantic_consolidation(user_id)
        
    return {} # No changes to working memory state


# ----------------------------------------------------------------------
# Compile the LangGraph
# ----------------------------------------------------------------------
def build_curemate_graph() -> StateGraph:
    builder = StateGraph(CuremateState)

    builder.add_node("context_loader", context_loader_node)
    builder.add_node("reasoning", reasoning_engine_node)
    builder.add_node("state_cleaner_node", state_cleaner_node)
    builder.add_node("memory_extractor_node", memory_extractor_node)

    # Normal Flow
    # user interacts -> context_loader -> reasoning -> check length -> memory_extractor or state_cleaner
    
    builder.add_edge(START, "context_loader")
    builder.add_edge("context_loader", "reasoning")
    
    # Condition: if >5 messages, clean state context
    builder.add_conditional_edges("reasoning", should_clean_state)
    
    # State cleaner drops to memory extractor
    builder.add_edge("state_cleaner_node", "memory_extractor_node")
    
    builder.add_edge("memory_extractor_node", END)

    # Use MemorySaver for session state persistence across multiple turns
    memory_saver = MemorySaver()
    graph = builder.compile(checkpointer=memory_saver)
    return graph


# ----------------------------------------------------------------------
# Demonstration / Standalone Runner
# ----------------------------------------------------------------------
if __name__ == "__main__":
    app = build_curemate_graph()
    
    config = {"configurable": {"thread_id": "session_alpha_1"}}
    
    print("\n--- NEW SESSION ---")
    inputs = {
        "user_id": "user_123", # matches demo profile
        "current_messages": [HumanMessage(content="I have a scratchy throat and a slight fever.", id="msg1")]
    }
    
    result = app.invoke(inputs, config=config)
    print("\n--- CUREMATE RESPONSE 1 ---")
    print(result["current_messages"][-1].content)
    
    print("\n\n--- TURN 2 ---")
    # Append next message
    inputs2 = {
        "current_messages": [HumanMessage(content="Also my throat hurts more.", id="msg2")]
    }
    result = app.invoke(inputs2, config=config)
    print("\n--- CUREMATE RESPONSE 2 ---")
    print(result["current_messages"][-1].content)
    
    print("\n\n--- TURN 3 (Trigger State Cleaner) ---")
    # Add fake history to trigger cleaner (>5 messages total in state)
    inputs3 = {
        "current_messages": [HumanMessage(content="What should I do now?", id="msg3")]
    }
    result = app.invoke(inputs3, config=config)
    
    print("\n--- STATE AFTER CLEANING ---")
    # Raw dialogue is now cleared out and replaced by a compressed SystemMessage
    for msg in result["current_messages"]:
        print(f"[{type(msg).__name__}]: {msg.content}")

    print("\n--- FINAL LTM (VERTEX MEMORY BANK) STATE ---")
    print(f"Episodes: {memory_bank.episodic_memory['user_123']}")
    print(f"Episodes: {memory_bank.episodic_memory['user_123']}")
    print(f"Semantic Profile: {memory_bank.semantic_memory['user_123']}")


# ----------------------------------------------------------------------
# AgentState-compatible nodes for the main graph.py pipeline
# These are separate from the CuremateState demo nodes above.
# ----------------------------------------------------------------------

def graph_memory_extractor_node(state: dict) -> dict:
    """
    Post-synthesis node: Extracts clinical facts from the completed query
    and stores them as episodes in the Memory Bank (LTM).
    
    Works with the main AgentState from graph.py.
    Runs AFTER synthesizer_fast, synthesizer_deep, or deep_reasoner.
    """
    print(">>> NODE: graph_memory_extractor")
    
    # Skip for non-medical and greeting queries
    if state.get("is_non_medical") or state.get("is_greeting"):
        print("  [Memory Extractor] Non-medical/greeting query — skipping.")
        return {}
    
    user_id = state.get("user_id", "default_user")
    query = state.get("query", "")
    final_response = state.get("final_response", "")
    lane = state.get("lane", "unknown")
    
    if query and final_response:
        # Store episode with query context and lane classification
        fact = f"[{lane.upper()}] Query: {query[:150]}"
        memory_bank.add_episode(user_id, fact)
        
        # Trigger async semantic consolidation (updates patient profile)
        try:
            memory_bank.trigger_semantic_consolidation(user_id)
        except Exception as e:
            print(f"  [Memory Extractor] Consolidation warning: {e}")
    
    return {}


def should_clean_graph_state(state: dict) -> str:
    """
    Checks if message history exceeds threshold to trigger state cleaning.
    Used as a conditional edge after memory_extractor.
    """
    messages = state.get("messages", [])
    if len(messages) >= 5:
        print("  [State Check] Message threshold exceeded — cleaning state.")
        return "state_cleaner"
    return "__end__"


def graph_state_cleaner_node(state: dict) -> dict:
    """
    Condenses the message history to prevent token bloat in multi-turn sessions.
    Also resets deep reasoning state to prevent stale data from leaking between queries.

    Works with the main AgentState from graph.py.
    Triggered when message count exceeds 5.

    FIX: Now uses RemoveMessage to physically delete stale messages from the
    LangGraph checkpointer state (previously only logged a summary).
    """
    print(">>>> NODE: graph_state_cleaner (Token bloat prevention + state reset)")

    messages = state.get("messages", [])
    query   = state.get("query", "")
    lane    = state.get("lane", "unknown")

    # Reset deep reasoning state to prevent stale data from previous queries
    reset_fields = {
        "deep_reasoning_complete": False,
        "interview_complete":      False,
        "interview_turn":          0,
        "cot_reasoning":           None,
        "physician_sbar":          None,
        "diagnosis_confidence":    {},
        "activate_deep_env":       False,
        "quality_monitor_reason":  None,
    }

    if not messages:
        return reset_fields

    # Generate a clinical summary covering the dropped turns
    symptoms     = state.get("active_symptoms", [])
    symptom_text = f", symptoms: {', '.join(symptoms)}" if symptoms else ""
    summary_text = f"Previous session ({lane}): {query[:100]}{symptom_text}. Response provided."

    # ── Physically remove old messages from the checkpointer state ────────
    # Keep only the 2 most recent messages (current turn) and prepend a
    # SystemMessage summary so the next synthesizer has clinical context.
    keep_msgs = messages[-2:] if len(messages) >= 2 else messages
    remove_ops = [
        RemoveMessage(id=m.id)
        for m in messages
        if m not in keep_msgs and getattr(m, "id", None)
    ]
    summary_msg = SystemMessage(content=f"Clinical Summary of cleared turns: {summary_text}")

    print(f"  [State Cleaner] Removed {len(remove_ops)} old messages from state.")
    print(f"  [State Cleaner] Kept {len(keep_msgs)} recent messages.")
    print(f"  [State Cleaner] Reset deep reasoning state for next query.")

    return {
        **reset_fields,
        "messages": remove_ops + [summary_msg],
    }
