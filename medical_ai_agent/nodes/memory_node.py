"""
Sister Nani — Memory Write-Back Node
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
After each completed conversation turn, distil usable long-term clinical facts
from the dialogue and persist them to the PostgreSQL `semantic_memory` table
with pgvector embeddings so the agent grows smarter with every interaction.

Trigger condition: called at the very end of the graph (after guardrail_grader)
when chat_history has at least config.MEMORY_MIN_MESSAGES turns.
"""
from __future__ import annotations

import hashlib
import json
import logging
import time
from typing import List

import numpy as np

from medical_ai_agent.database import get_db_connection
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.state import AgentState
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)


# ── Duplicate guard ─────────────────────────────────────────────────────────
# Avoid writing the same fact twice for the same patient within a session.
_written_hashes: dict[str, set] = {}   # patient_id → set of fact md5s


async def memory_writer_node(state: AgentState) -> dict:
    """
    End-of-turn Memory Writer.
    1. Uses Gemini to extract key clinical facts from the last exchange.
    2. Deduplicates against facts already in the DB for this patient.
    3. Persists new facts with their pgvector embedding to `semantic_memory`.
    """
    print("--- MEMORY WRITER: Extracting & Persisting Clinical Facts ---")

    patient_id   = state.get("patient_id", "")
    chat_history = state.get("chat_history", [])
    assessment   = state.get("clinical_assessment")
    final_msg    = state.get("final_message", "")

    # Guard: skip for L1 casual/greeting — no clinical facts to extract (saves ~1-2s LLM call)
    triage_level = state.get("triage_level", 0)
    if triage_level == 1:
        print("Memory Writer: skipping for L1 casual/greeting (no clinical data).")
        return {}

    # Guard: skip if not enough conversation to learn from
    if len(chat_history) < config.MEMORY_MIN_MESSAGES:
        print(f"Memory Writer: skipping (only {len(chat_history)} messages).")
        return {}

    # Build extraction context
    last_turns = chat_history[-6:]  # last 3 patient + 3 assistant turns
    history_str = "\n".join(f"{m['role'].capitalize()}: {m['content']}" for m in last_turns)

    assessment_str = ""
    if assessment:
        assessment_str = (
            f"Clinical Assessment: {assessment.assessment_summary}\n"
            f"Risks: {', '.join(assessment.risks_identified)}\n"
            f"Instructions: {assessment.triage_instructions}"
        )

    extraction_prompt = f"""
You are a clinical memory archivist for a medical AI.
Review this conversation excerpt and extract up to {config.MEMORY_MAX_FACTS_PER_RUN} SHORT, self-contained clinical facts worth remembering about the **patient** long-term.

RULES:
- Only extract facts, NOT advice (e.g. "Patient has T2DM since 2018", NOT "Take metformin after meals").
- Each fact must be a single sentence, under 20 words.
- Skip anything already generic or obvious.
- If nothing useful, return an empty list.

CONVERSATION:
{history_str}

{assessment_str}

Return JSON array of strings: ["fact 1", "fact 2"]
"""

    try:
        llm  = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
        resp = await invoke_with_retry(llm, extraction_prompt)

        raw = resp.content.strip()
        if "```json" in raw:
            raw = raw.split("```json")[1].split("```")[0].strip()
        elif "```" in raw:
            raw = raw.split("```")[1].split("```")[0].strip()

        facts: List[str] = json.loads(raw)
        if not facts:
            print("Memory Writer: no extractable facts in this turn.")
            return {}

        print(f"Memory Writer: extracted {len(facts)} fact(s) — persisting…")

    except Exception as e:
        logger.error(f"Memory Writer — extraction failed: {e}")
        return {}

    # ── Persist facts ────────────────────────────────────────────────────
    patient_hashes = _written_hashes.setdefault(patient_id, set())

    from medical_ai_agent.nodes.clinical_brain import get_cached_embedding

    try:
        async with get_db_connection() as conn:
            # Fetch existing fact summaries to avoid duplicates
            existing = await conn.fetch(
                "SELECT fact_summary FROM semantic_memory WHERE user_id = $1 AND is_active = TRUE",
                patient_id,
            )
            existing_strs = {row["fact_summary"].strip().lower() for row in existing}

            new_facts_written = 0
            for fact in facts:
                # In-memory dedup
                fact_hash = hashlib.md5(fact.strip().lower().encode()).hexdigest()
                if fact_hash in patient_hashes:
                    continue
                # DB dedup
                if fact.strip().lower() in existing_strs:
                    patient_hashes.add(fact_hash)
                    continue

                # Embed and store
                embedding_vec = await get_cached_embedding(fact)
                embedding_np  = np.array(embedding_vec, dtype=np.float32)

                await conn.execute(
                    """
                    INSERT INTO semantic_memory
                        (user_id, fact_summary, embedding, is_active, created_at)
                    VALUES ($1, $2, $3, TRUE, NOW())
                    ON CONFLICT DO NOTHING
                    """,
                    patient_id,
                    fact,
                    embedding_np,
                )

                patient_hashes.add(fact_hash)
                existing_strs.add(fact.strip().lower())
                new_facts_written += 1

        print(f"Memory Writer: wrote {new_facts_written} new fact(s) to semantic_memory.")

    except Exception as e:
        logger.error(f"Memory Writer — DB persist failed: {e}")

    return {}
