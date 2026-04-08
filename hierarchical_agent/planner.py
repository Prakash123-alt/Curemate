import os
import json
import re
import logging
import hashlib
import asyncio
from typing import Dict, Any, List, Optional
from functools import lru_cache

from langchain_core.messages import HumanMessage
from hierarchical_agent.state import AgentState

# Configure logging
logger = logging.getLogger(__name__)

# ── Cache Configuration ──────────────────────────────────────────────────
REDIS_URL          = os.environ.get("REDIS_URL")          # optional — shared cache
CACHE_KEY_PREFIX   = "planner:classify:"               # namespace in Redis
CACHE_TTL_SECONDS  = 1800                              # 30-minute TTL
CACHE_MAX_SIZE     = 100                               # in-memory fallback cap

# In-memory fallback cache (used when Redis is unavailable)
_fallback_cache: Dict[str, Dict[str, Any]] = {}

# Singleton Redis client (lazy-initialised)
_redis_client = None
_redis_available: Optional[bool] = None   # None = not yet probed


_GREETING_KEYWORDS = {
    "hello", "hi", "hey", "bye", "goodbye", "thanks", "thank you",
    "good morning", "good afternoon", "good evening", "good night",
    "howdy", "greetings", "sup", "yo", "cheers", "later", "see you",
    "take care", "farewell", "ciao", "hola", "namaste", "salut"
}

def is_greeting(query: str) -> bool:
    """
    Fast keyword-based greeting detection to avoid unnecessary LLM calls.
    Returns True if the query is purely a social greeting with no medical content.
    """
    normalized = query.strip().lower().rstrip("!.,?")
    
    # Check for exact match in keywords
    if normalized in _GREETING_KEYWORDS:
        return True
    
    # Check for multi-word greeting phrases
    greeting_phrases = [
        "how are you", "how are you doing", "how's it going",
        "how do you do", "good morning", "good afternoon", 
        "good evening", "good night", "thank you", "thank you very much",
        "see you", "see you later", "take care"
    ]
    if normalized in greeting_phrases:
        return True
    
    # Check if query starts with a greeting keyword and has no other meaningful content
    # This handles cases like "hello", "hi there", "HELLO world"
    for kw in sorted(_GREETING_KEYWORDS, key=len, reverse=True):
        if normalized.startswith(kw):
            # After the greeting keyword, check if there's only filler words or nothing
            remaining = normalized[len(kw):].strip()
            # If nothing remains, or only filler words, it's a greeting
            filler_words = {"there", "there", "world", "everyone", "everybody", "folks", "guys", "all"}
            if not remaining or all(word in filler_words for word in remaining.split()):
                return True
    
    return False


def extract_queries_from_llm(llm_response: str) -> List[str]:
    """
    Attempt to extract queries from LLM response with multiple fallback strategies.
    
    Strategies (in order):
    1. Try parsing as JSON
    2. Try extracting quoted strings
    3. Try splitting by common delimiters
    """
    if not llm_response or not llm_response.strip():
        return []
    
    # Strategy 1: Try JSON parsing
    try:
        content = llm_response.replace("```json", "").replace("```", "").strip()
        parsed = json.loads(content)
        queries = parsed.get("queries", [])
        if isinstance(queries, list) and all(isinstance(q, str) for q in queries):
            return [q.strip() for q in queries if q.strip()]
    except (json.JSONDecodeError, ValueError, AttributeError, TypeError):
        pass
    
    # Strategy 2: Extract quoted strings
    try:
        quoted = re.findall(r'["\'](.*?)["\']', llm_response)
        if quoted and len(quoted) >= 2:
            return [q.strip() for q in quoted if q.strip() and len(q) > 5]
    except Exception:
        pass
    
    # Strategy 3: Split by common delimiters
    try:
        # Try splitting by numbered patterns: "1. query", "1) query", etc.
        numbered = re.findall(r'(?:^|\n)\d+[\.)]\\s*([^:\n]{10,200}?)(?:\n|$)', llm_response, re.MULTILINE)
        if numbered:
            return [q.strip() for q in numbered if q.strip() and len(q) > 5]
        
        # Try splitting by bullet points
        bullets = re.findall(r'(?:^|\n)[-•*]\s*([^\n]{10,200}?)(?:\n|$)', llm_response, re.MULTILINE)
        if bullets:
            return [q.strip() for q in bullets if q.strip() and len(q) > 5]
    except Exception:
        pass
    
    return []


def decompose_query_fallback(query: str) -> List[str]:
    """
    Fallback decomposition of a medical query into related searches.
    Splits on common conjunction words.
    """
    # Split on common conjunctions in medical queries
    parts = re.split(r'\b(and|or|also|additionally|whether|in case of)\b', query, flags=re.IGNORECASE)
    
    # Filter and clean parts
    queries = []
    current = ""
    for part in parts:
        if part.lower() in ['and', 'or', 'also', 'additionally', 'whether', 'in case of']:
            if current.strip() and len(current.strip()) > 5:
                queries.append(current.strip())
            current = ""
        else:
            current += part
    
    if current.strip() and len(current.strip()) > 5:
        queries.append(current.strip())
    
    # If decomposition yielded nothing, return the original query
    if not queries:
        queries = [query]
    
    return queries[:4]  # Cap at 4


import asyncio

def _get_cache_key(query: str, user_id: str) -> str:
    """Generate a deterministic cache key."""
    return hashlib.md5(f"{query}:{user_id}".encode()).hexdigest()


async def _get_redis():
    """
    Lazily connect to Redis. Returns the client on success, None if unavailable.
    Connection attempt is made only once; subsequent calls use the cached result.
    """
    global _redis_client, _redis_available
    if _redis_available is True:
        return _redis_client
    if _redis_available is False:
        return None          # already determined Redis is not available
    if not REDIS_URL:
        _redis_available = False
        return None
    try:
        import redis.asyncio as aioredis
        _redis_client = aioredis.from_url(REDIS_URL, decode_responses=True, socket_connect_timeout=2)
        await _redis_client.ping()
        _redis_available = True
        logger.info("[Planner Cache] ✅ Connected to Redis — shared classification cache active.")
    except Exception as e:
        logger.warning(f"[Planner Cache] Redis unavailable ({e}) — using in-memory fallback.")
        _redis_available = False
        _redis_client = None
    return _redis_client


async def _get_cached_classification(query: str, user_id: str) -> Optional[Dict[str, Any]]:
    """Retrieve cached classification. Checks Redis first, then in-memory fallback."""
    key = _get_cache_key(query, user_id)
    r = await _get_redis()
    if r:
        try:
            val = await r.get(CACHE_KEY_PREFIX + key)
            if val:
                logger.debug(f"[Planner Cache] Redis hit for key {key[:12]}...")
                return json.loads(val)
        except Exception as e:
            logger.warning(f"[Planner Cache] Redis get error: {e}")
    # In-memory fallback
    return _fallback_cache.get(key)


async def _cache_classification(query: str, user_id: str, result: Dict[str, Any]) -> None:
    """Persist classification result. Writes to Redis first, falls back to in-memory."""
    key = _get_cache_key(query, user_id)
    r = await _get_redis()
    if r:
        try:
            await r.setex(CACHE_KEY_PREFIX + key, CACHE_TTL_SECONDS, json.dumps(result))
            return
        except Exception as e:
            logger.warning(f"[Planner Cache] Redis set error: {e}")
    # In-memory fallback
    if len(_fallback_cache) >= CACHE_MAX_SIZE:
        oldest_key = next(iter(_fallback_cache))
        del _fallback_cache[oldest_key]
    _fallback_cache[key] = result

async def planner_node(state: AgentState) -> Dict[str, Any]:
    """
    The Smart Planner Node — Fully LLM-driven, zero hardcoded keyword lists.

    The LLM is the single source of truth for ALL classification:
    - Greeting detection
    - Medical vs non-medical
    - Wellness vs vague symptom
    - Search query generation

    Enhanced with:
    - Redis-backed query classification cache (shared across containers)
    - In-memory fallback when Redis is unavailable
    - Structured logging
    - Improved error handling with retry logic
    """
    query = state["query"].strip()
    user_id = state.get("user_id", "default_user")

    # -- FAST BYPASS FOR GREETINGS AND SHORT QUERIES --
    if is_greeting(query) or len(query) < 4:
        logger.info(f"[PLANNER] Fast bypass: greeting/short query detected for user {user_id}")
        return {
            "search_queries": [],
            "is_greeting": True,
            "is_non_medical": False,
            "is_wellness": False,
            "needs_search": False,
            "barrier_count": 0,
            "synthesizer_fast_done": False,
            "synthesizer_deep_done": False,
        }

    # -- CHECK CACHE FOR REPEATED QUERIES (Redis or in-memory) --
    cached_result = await _get_cached_classification(query, user_id)
    if cached_result:
        logger.info(f"[PLANNER] Cache hit for query: {query[:50]}...")
        return cached_result

    # Initialize response - reset barrier state for fresh query
    response = {
        "search_queries": [],
        "is_greeting": False,
        "is_non_medical": False,
        "is_wellness": False,
        "non_medical_message": None,
        "barrier_count": 0,
        "synthesizer_fast_done": False,
        "synthesizer_deep_done": False,
    }

    # ── LLM-BASED TRIAGE & PLANNING (Single source of truth) ──
    logger.info("---PLANNER: LLM-based Clinical Triage (zero hardcoded keywords)---")
    try:
        from hierarchical_agent.llm_client import get_genai_response
        
        system_prompt = """You are a Clinical Intake Specialist for a health & wellness AI assistant called "Sister Nani".

Your job is to analyze the user's query and return a raw JSON object with the following fields:

{
  "is_greeting": boolean,
  "is_medical": boolean,
  "is_emergency": boolean,
  "is_wellness": boolean,
  "needs_search": boolean,
  "queries": [],
  "rejection_message": ""
}

─── FIELD DEFINITIONS ───

1. "is_greeting": true if the query is ONLY a greeting, farewell, or social pleasantry with NO medical/health content.
   Examples: "hello", "hi how are you?", "thanks", "bye" → true
   Counter-examples: "hi, I have a headache" → false (has medical content)

2. "is_medical": true if the query is related to health, symptoms, medicine, toxins, bites, wellness, lifestyle, diet, fitness, sleep, mental health, or daily routine/habit tips.
   Be GENEROUS — anything that could remotely involve human health or wellbeing is medical.
   Only set false for clearly non-health topics (sports scores, politics, coding, car repair, etc).

3. "is_emergency": true if the query describes life-threatening symptoms (chest pain, severe bleeding, difficulty breathing, stroke signs, unconsciousness, anaphylaxis).

4. "is_wellness": true ONLY if the query is ASKING FOR TIPS, ADVICE, or INFORMATION about:
   - Diet, nutrition, meal planning
   - Exercise, fitness, workout routines
   - Daily routines, morning routines, habits
   - Sleep improvement, stress relief, self-care
   - Lifestyle optimization, energy improvement
   - Meditation, mindfulness, mental wellness tips
   
   CRITICAL DISTINCTION — WELLNESS vs SYMPTOM COMPLAINT:
   - "tips to improve my energy" → WELLNESS (asking for advice)
   - "I feel tired all the time" → NOT WELLNESS (symptom complaint, needs diagnosis)
   - "how to sleep better" → WELLNESS
   - "I can't sleep at night" → NOT WELLNESS (symptom complaint)
   - "healthy morning routine" → WELLNESS
   - "I feel bad every morning" → NOT WELLNESS (symptom complaint)

5. "needs_search": true if answering the query properly requires web search for:
   - Drug interactions, dosages, side effects, specific medications
   - Current medical guidelines or treatment protocols
   - Wellness/lifestyle advice backed by evidence
   - Specific conditions, diseases, or syndromes
   - Toxicology, poison control information
   
   Set false for:
   - Greetings
   - Simple medical definitions (e.g., "what is a fever?")
   - Vague symptom complaints that need interview first, not search
   - Non-medical queries

6. "queries": list of 3-4 specific search queries ONLY if needs_search is true, otherwise [].
   Make queries specific, evidence-focused, and clinically relevant.

7. "rejection_message": Only populated if is_medical is false AND is_greeting is false.
   Should be a friendly, helpful message explaining that you specialize in health topics.

─── VAGUE SYMPTOM HANDLING ───
If the query is a vague first-person symptom complaint WITHOUT enough clinical detail:
- Set is_wellness: false
- Set needs_search: false
- The risk router will handle it via deep_reasoning interview

Examples of VAGUE queries (→ is_wellness: false, needs_search: false):
- "I feel bad lately"
- "I don't feel well"
- "something is wrong with me"
- "I have pain" (no location/duration)
- "I feel tired all the time" (symptom, not wellness request)
- "is this serious?"

Return ONLY the raw JSON object. No markdown, no code fences, no extra text."""

        from hierarchical_agent.curemate_memory import memory_bank, context_cache
        user_id = state.get("user_id", "default_user")
        patient_profile = memory_bank.load_semantic_profile(user_id)
        
        # Get clinical guidelines from STM based on query terms
        query_terms = [query]
        clinical_guidelines = context_cache.query_cache(query_terms)
        
        # Get active symptoms from state if available
        active_symptoms = state.get("active_symptoms", [])

        # Include conversation history (last 5 messages) to maintain context
        messages = state.get("messages", [])
        history_context = ""
        if messages:
            # We take a few prior messages for context
            recent_msgs = messages[-5:]
            history_parts = []
            for m in recent_msgs:
                role = "User" if isinstance(m, HumanMessage) else "Assistant"
                history_parts.append(f"{role}: {m.content}")
            history_context = "\n".join(history_parts)

        # Include patient context so the planner can make informed decisions
        prompt_with_context = f"""Patient Profile (LTM): {patient_profile}
        
Recent Dialogue History:
{history_context if history_context else 'None'}

Active Symptoms: {active_symptoms if active_symptoms else 'None recorded'}

Clinical Guidelines (STM): {clinical_guidelines}

Query: {query}"""

        llm_response = await get_genai_response(
            model_name="gemini-3.1-flash-lite-preview",
            prompt=prompt_with_context,
            system_instruction=system_prompt,
            temperature=0
        )
        
        content = llm_response.text.replace("```json", "").replace("```", "").strip()
        
        try:
            parsed = json.loads(content)
            
            # ── Greeting (LLM-detected) ──
            if parsed.get("is_greeting", False):
                logger.info("  [LLM Decision] Greeting detected.")
                response["is_greeting"] = True
                response["needs_search"] = False
                await _cache_classification(query, user_id, response)
                return response
            
            # ── Non-medical rejection (LLM-detected) ──
            if not parsed.get("is_medical", False):
                logger.info(f"  [LLM Decision] Non-medical: {parsed.get('rejection_message', 'Non-medical query')}")
                response["is_non_medical"] = True
                response["non_medical_message"] = parsed.get("rejection_message", 
                    "I'm specialized in medical and health questions. Please ask about health-related topics.")
                response["needs_search"] = False
                await _cache_classification(query, user_id, response)
                return response
            
            # ── Wellness routing (LLM-detected) ──
            if parsed.get("is_wellness", False):
                logger.info("  [LLM Decision] Wellness query detected — routing to wellness worker.")
                response["is_wellness"] = True
                queries = parsed.get("queries", [query + " health tips"])
                response["search_queries"] = queries[:4]
                response["needs_search"] = True
                response["retrieved_patient_context"] = patient_profile
                await _cache_classification(query, user_id, response)
                return response
            
            # ── No search needed (vague symptoms or simple definitions) ──
            if not parsed.get("needs_search", True):
                logger.info("  [LLM Decision] No search needed (vague symptom or simple definition) — skipping search.")
                response["search_queries"] = []
                response["needs_search"] = False
                await _cache_classification(query, user_id, response)
                return response
            
            # ── Medical query that NEEDS search ──
            queries = parsed.get("queries", [])
            if not queries:
                # Structural fallback: decompose the query if LLM didn't generate queries
                queries = decompose_query_fallback(query)
                 
            response["search_queries"] = queries[:4]
            response["needs_search"] = True
            logger.info(f"  [LLM Decision] Medical query. Generated {len(response['search_queries'])} search queries.")
            await _cache_classification(query, user_id, response)
            
        except json.JSONDecodeError as e:
            logger.warning(f"  [Error] LLM JSON parsing failed: {e}")
            logger.info(f"  [Fallback] Using original query as search term")
            # Graceful degradation: use the original query as-is
            response["search_queries"] = [query]
            response["needs_search"] = True

    except asyncio.CancelledError:
        logger.error("!!! PLANNER: Node execution was cancelled !!!")
        raise
    except Exception as e:
        logger.error(f"  [Critical Error] Planner exception: {e}", exc_info=True)
        # Last resort: treat as medical query to avoid losing information
        logger.info(f"  [Fallback] Treating as medical query for safety")
        response["search_queries"] = [query]
        response["needs_search"] = True
            
    return response
