import os
from medical_ai_agent.database import get_db_connection
import uuid
import logging
from typing import List
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.output_parsers import JsonOutputParser
from pydantic import BaseModel, Field
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.config import config

logger = logging.getLogger(__name__)

PG_URI = config.PG_URI

class ExtractedFact(BaseModel):
    category: str = Field(description="Category: 'medical_fact', 'preference', 'family_detail', or 'behavior'")
    summary: str = Field(description="The extracted fact summary.")
    importance: int = Field(description="Importance score from 1 to 5. 5 is critical (e.g., allergies).")

class ExtractedMemoryList(BaseModel):
    facts: List[ExtractedFact]

async def extract_and_store_memories_async(user_id: str, session_id: str):
    """
    Reads the user's recent chat history and extracts long-term semantic facts.
    These are saved to both SQLite (audit) and ChromaDB (vector search).
    """
    print(f"\n--- [MEMORY MANAGER] Running extraction for session {session_id} ---")
    
    # 1. Fetch Chat History
    try:
        async with get_db_connection() as conn:
            rows = await conn.fetch(
                '''SELECT role, content FROM chat_history 
                   WHERE session_id = $1 ORDER BY created_at ASC''', 
                session_id
            )
    except Exception as e:
        logger.error(f"Failed to fetch history for memory extraction: {e}")
        return

    if not rows:
        print("No chat history available for extraction.")
        return

    history_str = "\n".join([f"{row['role'].capitalize()}: {row['content']}" for row in rows])
    
    # 2. Extract Facts using Gemini
    try:
        llm = get_gemini_llm(model_name="gemini-2.5-flash", temperature=0)
    except Exception as e:
        print(f"Warning: Gemini init failed for memory extraction ({e}). Skipping...")
        return
        
    parser = JsonOutputParser(pydantic_object=ExtractedMemoryList)
    
    sys_prompt = f"""
    You are an expert AI Memory Extractor. Review the following conversation and extract any PERMANENT facts about the user.
    Ignore pleasantries and ephemeral details (like "I have a headache today").
    Focus on:
    - Chronic conditions or medical history newly mentioned
    - Specific allergies or severe side effects
    - User preferences (e.g., "I prefer taking medicine at night")
    - Family details (e.g., "My son's name is Rahul")
    
    Format output via instructions. If no permanent facts exist, return an empty list.
    
    {parser.get_format_instructions()}
    """
    
    messages = [
        SystemMessage(content=sys_prompt),
        HumanMessage(content=f"CONVERSATION:\n{history_str}")
    ]
    
    try:
        response = await invoke_with_retry(llm, messages)
        # Gemini 2.5 Flash can return content as a list of dicts instead of a plain string
        content_text = response.content
        if isinstance(content_text, list):
            content_text = " ".join([str(c.get("text", "")) for c in content_text if isinstance(c, dict)])
        parsed_data = parser.parse(content_text)
        
        # Handle cases where the parser returns a list of dicts directly instead of {'facts': [...]}
        if isinstance(parsed_data, list):
            facts = parsed_data
        elif isinstance(parsed_data, dict):
            facts = parsed_data.get("facts", [])
        else:
            facts = []
            
    except Exception as e:
        logger.error(f"Memory extraction failed: {e}")
        print(f"Memory extraction failed: {e}")
        return
        
    if not facts:
        print("No permanent facts found in this session.")
        return
        
    print(f"Extracted {len(facts)} permanent facts. Storing...")
    
    # 3. Store Facts in PostgreSQL (Relational + Vector)
    try:
        embeddings = VertexAIEmbeddings(model_name="text-embedding-004")
        
        async with get_db_connection() as conn:
            for fact in facts:
                mem_id = str(uuid.uuid4())
                # Generate Embedding and format as generic text
                fact_vector = await embeddings.aembed_query(fact['summary'])
                formatted_fact_vector = f"[{','.join(map(str, fact_vector))}]"
                
                # Coerce importance to integer explicitly
                try:
                    importance_val = int(fact.get('importance', 3))
                except (ValueError, TypeError):
                    importance_val = 3
                
                # PostgreSQL Insert - Use ::text::vector to completely bypass and override asyncpg's vector typecast restrictions
                await conn.execute('''
                    INSERT INTO semantic_memory (memory_id, user_id, memory_category, fact_summary, embedding, importance_score)
                    VALUES ($1, $2, $3, $4, $5::text::vector, $6)
                ''', mem_id, user_id, fact['category'], fact.get('summary', ''), formatted_fact_vector, importance_val)
                
                print(f"  -> Saved Memory: [{fact['category']}] {fact['summary']} (Vector length: {len(fact_vector)})")
            
        print("Memory storage complete.")
    except Exception as e:
        print(f"Database error during memory storage: {e}")
