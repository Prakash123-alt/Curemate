import asyncio
import hashlib
import logging
import psycopg2
import os
import json
import time
import numpy as np
from pgvector.asyncpg import register_vector
from medical_ai_agent.database import get_db_connection
from langchain_google_vertexai import VertexAIEmbeddings


class _GoogleAIEmbeddings:
    """Async-capable wrapper around VertexAIEmbeddings so the singleton exposes
    aembed_documents / aembed_query helpers needed by the RAG and memory nodes.
    Uses Vertex AI Application Default Credentials (ADC) — works on Cloud Run
    / GKE automatically; locally run `gcloud auth application-default login`.
    """

    def __init__(self, model: str):
        self._emb = VertexAIEmbeddings(
            model_name=model,
            project=config.GOOGLE_CLOUD_PROJECT or os.environ.get("GOOGLE_CLOUD_PROJECT"),
        )

    def embed_documents(self, texts: list) -> list:
        return self._emb.embed_documents(texts)

    def embed_query(self, text: str) -> list:
        return self._emb.embed_query(text)

    # Async shims — call sync methods in a thread pool executor
    async def aembed_documents(self, texts: list) -> list:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list:
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, self.embed_query, text)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_openai import ChatOpenAI
from medical_ai_agent.state import AgentState
from medical_ai_agent.models import PatientContext, ClinicalAssessment, RoutingDecision
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.config import config
from medical_ai_agent.knowledge_graph import neo4j_db

logger = logging.getLogger(__name__)

PG_URI = config.PG_URI

# Simple in-memory TTL cache for Patient Snapshots (L2 Optimization)
# Key: patient_id, Value: (timestamp, snapshot_dict)
_snapshot_cache = {}
SNAPSHOT_TTL_SECONDS = 300  # 5 minutes cache

# TTL cache for query embeddings (avoids repeated Vertex AI API calls for same query)
# Key: md5(query), Value: (timestamp, embedding_vector)
_embedding_cache: dict = {}
EMBEDDING_CACHE_TTL = 600  # 10 minutes

# TTL cache for semantic memories (avoids repeated DB reads for same user)
# Key: patient_id, Value: (timestamp, memories_str)
_memory_cache: dict = {}
MEMORY_CACHE_TTL = 300  # 5 minutes

# Pre-initialize heavy objects once
_embeddings = None

def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = _GoogleAIEmbeddings(model="text-embedding-004")
    return _embeddings

async def get_cached_embedding(query: str) -> list:
    """Return cached query embedding or fetch from Vertex AI and cache it.
    Saves ~500ms-1.5s per repeated query by avoiding redundant API calls.
    """
    global _embedding_cache
    now = time.time()
    key = hashlib.md5(query.encode()).hexdigest()
    if key in _embedding_cache:
        ts, vec = _embedding_cache[key]
        if now - ts < EMBEDDING_CACHE_TTL:
            print(f"⚡ EMBEDDING CACHE HIT for query: {query[:60]}...")
            return vec
    embeddings = get_embeddings()
    vec = await embeddings.aembed_query(query)
    _embedding_cache[key] = (now, vec)
    return vec

async def get_cached_memories(patient_id: str) -> str:
    """Return cached semantic memories or fetch from DB and cache."""
    global _memory_cache
    now = time.time()
    if patient_id in _memory_cache:
        ts, mem_str = _memory_cache[patient_id]
        if now - ts < MEMORY_CACHE_TTL:
            print(f"⚡ MEMORY CACHE HIT for patient: {patient_id}")
            return mem_str
    mem_str = "No long-term memories."
    try:
        async with get_db_connection() as conn:
            mem_results = await conn.fetch(
                "SELECT fact_summary FROM semantic_memory WHERE user_id = $1 AND is_active = TRUE",
                patient_id
            )
            if mem_results:
                facts = [row['fact_summary'] for row in mem_results]
                mem_str = "\n".join([f"- {fact}" for fact in facts])
                print(f"Fetched {len(facts)} long-term memory facts for user.")
    except Exception as e:
        print(f"PostgreSQL Memory Fetch Error: {e}")
    _memory_cache[patient_id] = (now, mem_str)
    return mem_str

async def _fetch_patient_snapshot(patient_id: str) -> dict:
    """
    Shared helper: Fetches the rich Patient Snapshot from PostgreSQL or Local Cache.
    Joins users + medical_profiles + medication_schedules for a complete picture.
    """
    current_time = time.time()
    
    # --- ASYNC / FAST-PATH CACHING LAYER ---
    if patient_id in _snapshot_cache:
        timestamp, cached_snapshot = _snapshot_cache[patient_id]
        if current_time - timestamp < SNAPSHOT_TTL_SECONDS:
            print(f"⚡ CACHE HIT: Retrieved snapshot for {patient_id} from local cache.")
            return cached_snapshot
        else:
            print(f"Cache expired for {patient_id}. Fetching fresh from DB.")
    else:
        print(f"Cache miss for {patient_id}. Fetching from DB.")

    snapshot = {
        "first_name": None, "age": None, "engagement_score": 50,
        "chronic_conditions": [], "allergies": None,
        "recent_meds": []
    }
    
    try:
        async with get_db_connection() as conn:
            # Patient Snapshot SQL — rich JOIN across 3 tables
            result = await conn.fetchrow("""
                SELECT 
                    u.first_name, u.age, u.engagement_score,
                    mp.chronic_conditions, mp.allergies,
                    json_agg(
                        json_build_object(
                            'medicine_name', mm.brand_name,
                            'composition', mm.composition,
                            'dosage', ms.dosage,
                            'anchor_event', ms.anchor_event,
                            'calculated_time', ms.calculated_time::text,
                            'current_streak', ms.current_streak
                        )
                    ) FILTER (WHERE ms.schedule_id IS NOT NULL) as recent_meds
                FROM users u
                LEFT JOIN medical_profiles mp ON u.user_id = mp.user_id
                LEFT JOIN medication_schedules ms ON u.user_id = ms.user_id
                LEFT JOIN medicines_master mm ON ms.medicine_id = mm.medicine_id
                WHERE u.user_id = $1
                GROUP BY u.user_id, mp.profile_id
            """, patient_id)
            
            if result:
                first_name, age, engagement, chronic_json, allergies, meds_json = result['first_name'], result['age'], result['engagement_score'], result['chronic_conditions'], result['allergies'], result['recent_meds']
                snapshot["first_name"] = first_name
                snapshot["age"] = age
                snapshot["engagement_score"] = engagement or 50
                # chronic_conditions is JSONB in the schema
                if chronic_json:
                    snapshot["chronic_conditions"] = chronic_json if isinstance(chronic_json, list) else [str(chronic_json)]
                snapshot["allergies"] = allergies
                snapshot["recent_meds"] = meds_json if meds_json else []
                print(f"Patient Snapshot: {first_name}, age {age}, conditions: {chronic_json}")
            else:
                print(f"Patient {patient_id} not found in DB. Using empty snapshot.")
            
    except Exception as e:
        print(f"Patient Snapshot SQL Error: {e}. Using empty snapshot.")
    
    # Save the successful fetch to the cache
    _snapshot_cache[patient_id] = (current_time, snapshot)
    
    return snapshot


async def context_retrieval_node(state: AgentState):
    """
    Layer 2: Full Context Retrieval (for L3 Complex queries).
    Fetches Patient Snapshot + Long-Term Semantic Memories IN PARALLEL.
    Optimized: parallel asyncio.gather() + memory cache (saves ~300-500ms).
    """
    print("--- LAYER 2: CONTEXT RETRIEVAL (Full — L3 Path) ---")
    patient_id = state.get("patient_id")
    print(f"Retrieving full context for patient: {patient_id}")

    # Run snapshot and memory fetch in parallel instead of sequentially
    snapshot, long_term_memories_str = await asyncio.gather(
        _fetch_patient_snapshot(patient_id),
        get_cached_memories(patient_id)
    )

    # Convert snapshot to PatientContext for backward compatibility
    patient_context_obj = PatientContext(
        patient_id=patient_id,
        chronic_conditions=snapshot.get("chronic_conditions", []),
        allergies=[a.strip() for a in snapshot["allergies"].split(',')] if snapshot.get("allergies") and snapshot["allergies"] != "None" else []
    )

    return {
        "patient_context": patient_context_obj,
        "patient_snapshot": snapshot,
        "long_term_memories": long_term_memories_str
    }


async def context_retrieval_fast_node(state: AgentState):
    """
    L2 Fast Path: Patient Snapshot ONLY (no RAG, no DeepSeek).
    Fetches the patient's data from PostgreSQL and routes directly to persona.
    Used for simple clinical queries like "What are my allergies?" or "When is my next pill?"
    """
    print("--- L2 FAST PATH: CONTEXT RETRIEVAL (DB Snapshot Only) ---")
    patient_id = state.get("patient_id")
    
    # Fetch Patient Snapshot
    snapshot = await _fetch_patient_snapshot(patient_id)
    
    # Convert to PatientContext for the persona node
    patient_context_obj = PatientContext(
        patient_id=patient_id,
        chronic_conditions=snapshot.get("chronic_conditions", []),
        allergies=[a.strip() for a in snapshot["allergies"].split(',')] if snapshot.get("allergies") and snapshot["allergies"] != "None" else []
    )
    
    # Build a human-readable snapshot string for the persona node to use
    snapshot_summary = f"""PATIENT DATABASE SNAPSHOT:
Name: {snapshot.get('first_name', 'Unknown')}
Age: {snapshot.get('age', 'Unknown')}
Chronic Conditions: {', '.join(snapshot.get('chronic_conditions', [])) or 'None recorded'}
Allergies: {snapshot.get('allergies', 'None recorded')}
Engagement Score: {snapshot.get('engagement_score', 50)}
Current Medications: {json.dumps(snapshot.get('recent_meds', []), indent=2, default=str)}"""
    
    print(f"L2 snapshot ready for persona. Skipping RAG and DeepSeek.")
    
    return {
        "patient_context": patient_context_obj,
        "patient_snapshot": snapshot,
        # Store snapshot summary in retrieved_guidelines so persona can use it
        "retrieved_guidelines": snapshot_summary,
    }

async def aiims_rag_node(state: AgentState):
    """
    Layer 2: Hybrid GraphRAG (Neo4j + pgvector).
    Retrieves highest matching documents from local pgvector database AND
    1st-degree relationship paths from the Neo4j Knowledge Graph.
    """
    print("--- LAYER 2: HYBRID GRAPH-RAG (Neo4j + pgvector) ---")
    prescription = state.get("extracted_prescription")
    chat_history = state.get("chat_history", [])
    
    # --- 1. Construct Search Query ---
    if prescription and prescription.symptoms:
        symptoms = ", ".join(prescription.symptoms)
        search_query = f"Clinical management and treatment guidelines for: {symptoms}"
    elif chat_history:
        latest_msgs = [msg['content'] for msg in chat_history if msg['role'] == 'user']
        if latest_msgs:
            search_query = latest_msgs[-1]
        else:
            return {"retrieved_guidelines": "No data to run RAG against."}
    else:
        return {"retrieved_guidelines": "No data to run RAG against."}
        
    print(f"RAG Search Query: {search_query}")
    
    # Define retrieval tasks for parallelism
    async def get_graph_context():
        try:
            from pydantic import BaseModel, Field
            class QueryEntities(BaseModel):
                entities: list[str] = Field(description="Key medical entities (Diseases, Drugs, Symptoms) from the query")

            llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
            entity_chain = ChatPromptTemplate.from_template(
                "Extract strictly the medical entities from this query to search a graph database: {query}"
            ) | llm.with_structured_output(QueryEntities)
            
            extracted = await entity_chain.ainvoke({"query": search_query})
            
            if extracted.entities:
                async_driver = await neo4j_db.connect_async()
                graph_results = []
                
                async def _fetch_graph(tx, entity_name):
                    query = """
                    MATCH (source)-[r]->(target)
                    WHERE toLower(source.name) CONTAINS toLower($name) 
                       OR toLower(target.name) CONTAINS toLower($name)
                    RETURN labels(source)[0] AS src_type, source.name AS src_name, 
                           type(r) AS rel_type, r.context AS context,
                           labels(target)[0] AS tgt_type, target.name AS tgt_name
                    LIMIT 10
                    """
                    result = await tx.run(query, name=entity_name)
                    records = await result.values()
                    return records
                
                # Parallelize entity queries instead of sequential for-loop (~200-400ms saved)
                async def _fetch_for_entity(entity: str):
                    async with async_driver.session() as session:
                        return await session.execute_read(_fetch_graph, entity)

                all_records = await asyncio.gather(*[_fetch_for_entity(e) for e in extracted.entities])
                for records in all_records:
                    for src_type, src_name, rel_type, context, tgt_type, tgt_name in records:
                        ctx_str = f" ({context})" if context else ""
                        graph_results.append(f"[{src_type}] {src_name} - {rel_type}{ctx_str} -> [{tgt_type}] {tgt_name}")
                
                if graph_results:
                    return "KNOWLEDGE GRAPH RELATIONSHIPS:\n" + "\n".join(set(graph_results))
            return ""
        except Exception as e:
            print(f"Neo4j Graph Retrieval Error: {e}")
            return ""

    async def get_vector_context():
        """Batch-embed multiple focused sub-queries → single Vertex AI API call → parallel pg scans."""
        try:
            DISTANCE_THRESHOLD = 0.45

            # ── Build focused sub-queries for better recall ─────────────────
            sub_queries = [search_query]
            if prescription:
                if prescription.medicines:
                    meds_str = ", ".join([m.name for m in prescription.medicines])
                    sub_queries.append(f"Drug interactions and contraindications for: {meds_str}")
                if prescription.symptoms:
                    sym_str = ", ".join(prescription.symptoms)
                    sub_queries.append(f"Emergency red flags and differential diagnosis for: {sym_str}")

            # ── Batch embed all sub-queries in ONE API call ──────────────────
            # aembed_documents([q1, q2, q3]) → 1 network round-trip instead of N
            print(f"⚡ BATCH EMBED: {len(sub_queries)} sub-queries in one Vertex AI call")
            embeddings_obj = get_embeddings()
            all_vectors = await embeddings_obj.aembed_documents(sub_queries)

            seen_contents: set = set()
            all_good_results: list = []

            async with get_db_connection() as conn:
                # Run one vector scan per sub-query (still parallel inside gather elsewhere)
                for vec in all_vectors:
                    query_np = np.array(vec, dtype=np.float32)
                    rows = await conn.fetch(
                        "SELECT content, embedding <=> $1 AS dist FROM aiims_guidelines ORDER BY embedding <=> $1 LIMIT 4",
                        query_np,
                    )
                    for row in rows:
                        if row["dist"] < DISTANCE_THRESHOLD and row["content"] not in seen_contents:
                            all_good_results.append(row["content"])
                            seen_contents.add(row["content"])

            if all_good_results:
                return "GUIDELINE TEXT (AIIMS PDF):\n---\n" + "\n---\n".join(all_good_results)
            return ""
        except Exception as e:
            print(f"pgvector Retrieval Error: {e}")
            return ""

    # Run in parallel!
    graph_context, vector_context = await asyncio.gather(get_graph_context(), get_vector_context())
    
    # --- 4. Combine Hybrid Context ---
    combined_guidelines = ""
    if graph_context:
        combined_guidelines += graph_context + "\n\n"
    if vector_context:
        combined_guidelines += vector_context
        
    if not combined_guidelines.strip():
        combined_guidelines = "No highly relevant guidelines found for this query in Graph or Vector DB. Use general clinical knowledge safely."
        
    return {"retrieved_guidelines": combined_guidelines.strip()}

async def search_decision_node(state: AgentState):
    """
    Layer 2.5: Search Decision (Gemini Flash).
    Determines if Web Search is needed before DeepSeek reasoning.
    """
    print("--- LAYER 2.5: SEARCH DECISION (Gemini) ---")
    prescription = state.get("extracted_prescription")
    patient_context = state.get("patient_context")
    guidelines = state.get("retrieved_guidelines")
    chat_history = state.get("chat_history", [])
    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
    long_term_memories = state.get("long_term_memories", "No long-term memories.")
    research_count = state.get("research_iteration_count", 0)
    
    # If we are in this node (L2 or L3 path), it's already clinical. 
    # The triage_node handles the high-level classification.
    # We only need to decide if we need WEB SEARCH.
    if research_count >= 2:
        print("Max research iterations reached. Proceeding to reasoning.")
        return {"requires_research": False, "next_node": "reasoning"}

    try:
        from langchain_core.tools import tool
        from pydantic import BaseModel, Field
        from langchain_core.messages import SystemMessage, HumanMessage

        class search(BaseModel):
            """Use this tool to search the web for external knowledge or highly specific clinical queries when guidelines are insufficient."""
            query: str = Field(description="The query to search the web for.")

        llm_base = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        llm = llm_base.bind_tools([search])

        research_prompt = f"""
        You are a Clinical Triage AI. Review the patient context and the AIIMS Guidelines.
        If the guidelines provide enough information to safely formulate an assessment, just reply 'Proceed'. 
        If crucial specific details are missing, or if the case is SEVERE/HIGH-RISK (L3), use the search tool to find:
        1. Emergency red flags for the specific symptoms.
        2. Potential causes/Differential diagnosis to build better questions.
        
        Guidelines: {guidelines}
        User History: {history_str}
        Previous Search Results (Do NOT repeat the same search): {state.get('research_results', 'None yet')}
        """
        response = await llm.ainvoke([HumanMessage(content=research_prompt)])
        
        if hasattr(response, "tool_calls") and response.tool_calls:
            tool_call = response.tool_calls[0]
            if tool_call["name"] == "search":
                query = tool_call["args"].get("query", "")
                print(f"Gemini Thinking triggered Web Search. Query: '{query}'")
                return {
                    "requires_research": True,
                    "research_query": query,
                    "next_node": "researcher"
                }

    except Exception as e:
        logger.error(f"Search Decision Error: {str(e)}")
        
    return {"requires_research": False, "next_node": "reasoning"}


async def reasoning_node(state: AgentState):
    """
    Layer 2.7: Clinical Brain (DeepSeek-R1).
    Processes all gathered data using deep Chain-of-Thought to produce the final clinical assessment.
    """
    print("--- LAYER 2.7: CLINICAL REASONING (DeepSeek-R1) ---")
    prescription = state.get("extracted_prescription")
    patient_context = state.get("patient_context")
    guidelines = state.get("retrieved_guidelines")
    chat_history = state.get("chat_history", [])
    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
    long_term_memories = state.get("long_term_memories", "")
    research_results = state.get("research_results")
    
    context_str = f"""
    RECENT CONVERSATION HISTORY:
    {history_str if history_str else 'No prior messages in this session.'}
    
    PATIENT HISTORY:
    Conditions: {', '.join(patient_context.chronic_conditions) if patient_context and patient_context.chronic_conditions else 'None'}
    Allergies: {', '.join(patient_context.allergies) if patient_context and patient_context.allergies else 'None'}
    Long-Term Clinical Facts: {long_term_memories}
    
    CURRENT PRESCRIPTION / SYSTEM DATA:
    Symptoms: {', '.join(prescription.symptoms) if prescription else 'N/A'}
    Medicines: {', '.join([f"{m.name} ({m.strength}, {m.frequency})" for m in prescription.medicines]) if prescription else 'N/A'}
    
    AIIMS GUIDELINES (Internal Knowledge):
    {guidelines}
    """
    if research_results:
        context_str += f"\nEXTERNAL SEARCH RESULTS:\n{research_results}\n"

    try:
        from langchain_openai import ChatOpenAI
        from langchain_core.output_parsers import JsonOutputParser
        from medical_ai_agent.models import ClinicalAssessment
        from langchain_core.messages import SystemMessage, HumanMessage
        
        # We will use DeepSeek R1 API via OpenAI client format
        deepseek_api_key = os.getenv("DEEPSEEK_API_KEY", "")
        if not deepseek_api_key:
            print("⚠️ DEEPSEEK_API_KEY not found. Falling back to Gemini for reasoning.")
            llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        else:
            try:
                llm = ChatOpenAI(
                    base_url="https://api.deepseek.com/v1",
                    api_key=deepseek_api_key,
                    model="deepseek-reasoner",
                    temperature=0
                )
            except Exception as e:
                print(f"Failed to initialize DeepSeek client: {e}. Falling back to Gemini.")
                llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)

        parser = JsonOutputParser(pydantic_object=ClinicalAssessment)
        
        system_prompt = (
            "You are an expert Clinical AI logic core. "
            "Analyze the patient context, medicines, history, search results, and guidelines using Chain-of-Thought reasoning. "
            "PROTOCOL HIERARCHY RULE: If the AIIMS Guidelines provide a specific treatment protocol (e.g., dosage, duration, medicine names) for the symptoms described, YOU MUST INCLUDE IT in the `triage_instructions`. "
            "Format it explicitly: 'According to AIIMS guidelines, the standard protocol is [Dosage] for [Duration].' "
            "DO NOT simply say 'Consult a doctor' if a protocol exists. "
            "Instead, provide specific 'Red Flags'—tell the patient exactly WHICH worsening symptoms require an ER visit (e.g., 'If fever crosses 102F...'). "
            "Finally, provide a concise summary of their symptoms that they can show a doctor if needed. "
            "If the information provided is insufficient to provide a safe and accurate assessment, "
            "set `requires_more_info` to `True` and list the specific diagnostic questions needed in `missing_info_questions`. "
            "SPECIFICITY RULE: Do NOT ask generic questions like 'What are your symptoms?' if the user has already mentioned them. "
            "Instead, ask deep follow-ups based on the reported symptom (e.g., 'Is the blurry vision in both eyes?', 'Is the headache pulsating?'). "
            "MEMORY RULE: The user may only answer some of your previous questions. Do NOT repeat the exact same questions they ignored unless absolutely critical for safety. Frame new questions naturally based on their latest input. "
            f"You MUST output exactly matching this JSON schema and nothing else:\n{parser.get_format_instructions()}"
        )
        
        # ── DeepSeek: stream reasoning_content separately ─────────────────────
        # Streaming surfaces the Chain-of-Thought trace in real-time, which:
        #   1. Cuts perceived latency (first answer token ~2s faster)
        #   2. Exposes reasoning trace to LangSmith for auditability
        content = ""
        reasoning_trace = ""

        if deepseek_api_key and isinstance(llm, ChatOpenAI):
            try:
                from openai import AsyncOpenAI
                client_ds = AsyncOpenAI(
                    base_url="https://api.deepseek.com/v1",
                    api_key=deepseek_api_key,
                )
                print("DeepSeek R1 streaming (Chain-of-Thought + Answer)...")
                async with client_ds.chat.completions.stream(
                    model="deepseek-reasoner",
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user",   "content": f"Assess the following data:\n{context_str}"},
                    ],
                    temperature=0,
                ) as stream:
                    async for chunk in stream:
                        delta = chunk.choices[0].delta if chunk.choices else None
                        if delta:
                            rc = getattr(delta, "reasoning_content", None) or ""
                            if rc:
                                reasoning_trace += rc
                            if delta.content:
                                content += delta.content
                if reasoning_trace:
                    print(f"DeepSeek CoT ({len(reasoning_trace)} chars): {reasoning_trace[:200]}...")
            except Exception as stream_err:
                logger.warning(f"DeepSeek streaming failed ({stream_err}), falling back to invoke.")
                response = await invoke_with_retry(
                    llm,
                    [
                        SystemMessage(content=system_prompt),
                        HumanMessage(content=f"Assess the following data:\n{context_str}"),
                    ]
                )
                content = response.content
        else:
            print("Gemini reasoning logic executing (non-streaming)...")
            response = await invoke_with_retry(
                llm,
                [
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=f"Assess the following data:\n{context_str}"),
                ]
            )
            content = response.content
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
            
        import json
        assessment_dict = json.loads(content)
        assessment = ClinicalAssessment(**assessment_dict)
        
        return {
            "clinical_assessment": assessment,
            "next_node": "guardrail_grader" # Route to the new strict safety grader
        }
        
    except Exception as e:
        logger.error(f"Reasoning Error: {str(e)}")
        return {
            "errors": [f"Reasoning Node Error: {str(e)}"],
            "next_node": "persona"
        }

async def l2_reasoning_node(state: AgentState):
    """
    Layer 2: Midrange Clinical Brain (Gemini 2.5 Flash).
    Solves basic to midrange problems using RAG and Search results.
    """
    print("--- LAYER 2: MIDRANGE REASONING (Gemini Flash) ---")
    prescription = state.get("extracted_prescription")
    patient_context = state.get("patient_context")
    guidelines = state.get("retrieved_guidelines")
    chat_history = state.get("chat_history", [])
    context_summary = state.get("context_summary", "")
    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history])
    if context_summary:
        history_str = f"PRIOR CONVERSATION SUMMARY: {context_summary}\n\nRECENT MESSAGES:\n{history_str}"
    research_results = state.get("research_results", "None.")

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", (
            "You are an expert clinical AI (Gemini 2.5 Flash). Analyze the patient context, AIIMS guidelines, and search results to provide a safe, midrange medical assessment. "
            "PROTOCOL HIERARCHY RULE: If the AIIMS Guidelines provide a specific treatment protocol (e.g., dosage, duration, medicine names) for the symptoms described, YOU MUST INCLUDE IT in the `triage_instructions`. "
            "Format it explicitly: 'According to AIIMS guidelines, the standard protocol is [Dosage] for [Duration].' "
            "DO NOT simply say 'Consult a doctor' if a protocol exists. Instead, provide specific 'Red Flags'—tell the patient exactly WHICH worsening symptoms require an ER visit. "
            "Finally, provide a concise summary of their symptoms that they can show a doctor if needed. "
            "If the information is insufficient for a safe assessment, or if the case is too complex/dangerous for midrange reasoning, "
            "set `is_escalation_required` to `True` to trigger the DeepSeek (L3) reasoning path. "
            "ESCALATION RULE: If the user reports severe symptoms (e.g., sudden blurry vision, severe chest pain, neurological issues) or you lack confidence, you MUST set `is_escalation_required` to `True` immediately. "
            "If you need more details from the user for a standard case, set `requires_more_info` to `True` and list `missing_info_questions`. "
            "SPECIFICITY RULE: Do NOT ask generic questions if the user has already mentioned symptoms. Ask targeted follow-ups. "
            "MEMORY RULE: The user may only answer some of your previous questions. Do NOT repeat the exact same questions they ignored unless absolutely critical for safety. Frame new questions naturally based on their latest input."
        )),
        ("human", """
        Analyze:
        History: {history}
        Guidelines: {guidelines}
        Research: {research}
        Prescription: {prescription}
        Context: {context}
        Latest User Message: {user_input}
        """)
    ])
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0).with_structured_output(ClinicalAssessment)
        chain = prompt_template | llm
        
        assessment = await invoke_with_retry(
            chain,
            {
                "history": history_str,
                "guidelines": guidelines,
                "research": research_results,
                "prescription": str(prescription),
                "context": str(patient_context),
                "user_input": state.get("user_input", "")
            }
        )
        
        eval_dict = {
            "clinical_assessment": assessment,
            "next_node": "guardrail_grader"
        }
        
        # FIX: Break the infinite loop! If escalating, promote the triage level.
        if assessment.is_escalation_required:
            eval_dict["triage_level"] = 3
            
        return eval_dict
    except Exception as e:
        logger.error(f"L2 Reasoning Error: {str(e)}")
        return {"errors": [f"L2 Reasoning Node Error: {str(e)}"], "next_node": "persona"}
def symptom_clarifier_node(state: AgentState):
    """
    Symptom Clarification Node (Diagnostic Interview).
    Asks dynamic follow-up questions when symptoms are reported.
    Uses 'clarification_questions' from triage if available.
    """
    print("--- SYMPTOM CLARIFIER NODE (Diagnostic Interview) ---")
    user_input = state.get("user_input", "")
    chat_history = state.get("chat_history", [])
    clarification_questions = state.get("clarification_questions", [])
    history_str = "\n".join([f"{msg['role'].capitalize()}: {msg['content']}" for msg in chat_history[-4:]])
    
    # Construct specific instructions for questions
    if clarification_questions:
        questions_str = "\n".join([f"- {q}" for q in clarification_questions])
        instructions = f"The triage system identified these specific missing details. You MUST ask about them:\n{questions_str}"
    else:
        instructions = (
            "The user mentioned symptoms but context is missing. You MUST ask:\n"
            "1. What did they eat recently?\n"
            "2. How did this happen/duration?\n"
            "3. Any pain in legs or stomach?"
        )

    # Incorporating the user_input acknowledgement
    system_prompt_content = (
        "You are Sister Nani, a caring and wise Indian health companion. "
        "The user has mentioned symptoms. "
        f"The user just said: '{user_input}'. " 
        "Before we can provide a clinical assessment, we need more information. "
        "Formulate a warm, empathetic message in your signature style that ACKNOWLEDGES what they just said, and then asks these specific diagnostic questions. Do NOT give medical advice yet. "
        f"{instructions}\n"
        "\n"
        "Combine these into a single caring response. Do not use bullet points. "
        "Keep it in 2-4 sentences. Use a blend of English and Hindi terms if natural (like 'beta', 'pereshani')."
    )

    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt_content),
        ("user", "USER HISTORY:\n{history}\n\nUSER MESSAGE:\n{query}")
    ])
    
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0.7)
        chain = prompt | llm
        response = chain.invoke({"query": user_input, "history": history_str})
        
        clarification_msg = response.content
        print(f"Clarification Message: {clarification_msg}")
        
        return {
            "final_message": clarification_msg,
            "symptoms_clarified": False,
            "triage_level": 1
        }
    except Exception as e:
        logger.error(f"Symptom Clarifier Error: {e}")
        return {"final_message": "Oh beta, I'm sorry you're not feeling well. To help you better, can you tell me what you ate today, how this started, and if you have any pain in your legs or stomach?"}


async def differential_diagnosis_node(state: AgentState) -> dict:
    """
    DDx Node: Ranked Differential Diagnosis.
    Sits between aiims_rag and search_decision on the L3 path.
    Uses Gemini Flash to produce a ranked list of possible diagnoses from the
    patient's history, retrieved AIIMS guidelines, and detected symptoms.
    The ranked DDx is injected back into retrieved_guidelines so that
    the downstream reasoning LLM (DeepSeek) has structured hypotheses to reason over.

    Why this matters:
      •  Forces the model to consider alternative diagnoses — not just the obvious one.
      •  A 10% 'emergency rule-out' (e.g., Sepsis behind 'fever + confusion') ensures
         rare but life-threatening conditions are never silently dismissed.
      •  The probability score drives 'needs_human_review' when an emergency DDx
         is credible (probability > 0.2 AND red_flag = true).
    """
    print("--- DDx NODE: Ranked Differential Diagnosis ---")

    triage_level   = state.get("triage_level", 3)
    # DDx only runs on the full L3 complex path — skip for L1/L2 speed
    if triage_level < 3:
        return {}

    chat_history    = state.get("chat_history", [])
    patient_context = state.get("patient_context")
    guidelines      = state.get("retrieved_guidelines", "")
    snapshot        = state.get("patient_snapshot", {})

    history_str      = "\n".join([f"{m['role'].capitalize()}: {m['content']}" for m in chat_history[-6:]])
    chronic_str      = ", ".join(patient_context.chronic_conditions) if patient_context else "None"
    allergies_str    = ", ".join(patient_context.allergies) if patient_context else "None"
    meds_str         = ", ".join(
        [m.get("medicine_name", "") for m in snapshot.get("recent_meds", []) if m.get("medicine_name")]
    ) or "None"

    ddx_prompt = f"""You are a Senior Indian Clinician reviewing a patient case.
Produce a ranked Differential Diagnosis (DDx) — top 3 most likely diagnoses based on the evidence below.

PATIENT PROFILE:
Chronic Conditions: {chronic_str}
Allergies: {allergies_str}
Current Medications: {meds_str}

RECENT CONVERSATION:
{history_str}

RETRIEVED AIIMS GUIDELINES (summarised):
{guidelines[:2500]}

Return a JSON array (sorted by probability descending):
[
  {{"rank": 1, "diagnosis": "...", "probability": 0.75, "evidence": "brief 1-line evidence", "red_flag": false}},
  {{"rank": 2, "diagnosis": "...", "probability": 0.15, "evidence": "...", "red_flag": false}},
  {{"rank": 3, "diagnosis": "Emergency rule-out: ...", "probability": 0.10, "evidence": "...", "red_flag": true}}
]

RULES:
- Be specific (e.g. "T2DM Decompensation" not just "Diabetes").
- The rank-3 entry MUST always include at least one serious/emergency rule-out.
- Set red_flag=true if this diagnosis could be life-threatening if missed.
- Output ONLY the JSON array.
"""
    try:
        llm      = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        response = await invoke_with_retry(llm, ddx_prompt)

        raw = response.content.strip()
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        ddx_list: list = json.loads(raw)

        # Emergency escalation: any red-flag DDx with probability > 0.20
        emergency_ddx = [d for d in ddx_list if d.get("red_flag") and d.get("probability", 0) > 0.20]
        has_emergency  = bool(emergency_ddx)

        print(f"DDx complete: {len(ddx_list)} diagnoses | emergency flag: {has_emergency}")
        for d in ddx_list:
            emoji = "🚨" if d.get("red_flag") else "  "
            print(f"  {emoji} {d.get('probability', 0):.0%} — {d.get('diagnosis', '?')}")

        # Inject DDx summary into guidelines so reasoning LLM uses it
        ddx_block = "\n\nDIFFERENTIAL DIAGNOSIS (Ranked):\n" + "\n".join([
            f"  {d.get('rank', i+1)}. ({d.get('probability', 0):.0%}) {d.get('diagnosis', '?')}"
            f" — {d.get('evidence', '')}{'  [RED FLAG]' if d.get('red_flag') else ''}"
            for i, d in enumerate(ddx_list)
        ])
        updated_guidelines = (guidelines + ddx_block) if guidelines else ddx_block

        result: dict = {
            "differential_diagnoses": ddx_list,
            "retrieved_guidelines":   updated_guidelines,
        }
        if has_emergency:
            result["needs_human_review"] = True

        return result

    except Exception as e:
        logger.error(f"DDx Node Error: {e}")
        return {}
