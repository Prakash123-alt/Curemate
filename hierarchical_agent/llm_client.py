import os
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()

import asyncio
import time
from typing import List, Dict, Any, Optional

# Singleton clients
_client = None

def get_genai_client():
    """Get the singleton native GenAI client (API Key auth — same as test_llm.py)"""
    global _client
    if _client is None:
        # Prioritize GOOGLE_CLOUD_API_KEY but fallback to GOOGLE_API_KEY
        api_key = os.environ.get("GOOGLE_CLOUD_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        # NOTE: API key auth and project/location are mutually exclusive in the native SDK
        # When using API key with vertexai=True, the SDK handles project routing automatically
        _client = genai.Client(
            api_key=api_key,
        )
        print(f"[LLM Client] Initialized GenAI client with API key")
    return _client

async def get_genai_response(
    model_name: str, 
    prompt: str, 
    system_instruction: str = None,
    temperature: float = 0,
    tools: list = None,
    use_grounding: bool = False,
    include_thoughts: bool = False,
    max_retries: int = 3
):
    """
    Standardized async helper for simple text generation using native SDK.
    Includes robustness (retries), Google Search grounding, and Thinking mode.
    """
    client = get_genai_client()
    
    # Map invalid model names to valid ones (gemini-3.1 doesn't exist)
    if "3.1" in model_name:
        model_name = "gemini-2.5-flash"
    
    # 1. Handle Tools (Grounding)
    if use_grounding:
        if tools is None: tools = []
        # Add Google Search Retrieval tool
        tools.append(types.Tool(
            google_search=types.GoogleSearch()
        ))

    # 2. Handle Thinking Mode
    thinking_config = None
    if include_thoughts and "thinking" in model_name.lower():
        thinking_config = types.ThinkingConfig(include_thoughts=True)

    config = types.GenerateContentConfig(
        temperature=temperature,
        system_instruction=system_instruction,
        tools=tools,
        thinking_config=thinking_config
    )
    
    # 3. Robust Execution Loop (Retries)
    last_error = None
    for attempt in range(max_retries):
        try:
            response = await client.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config
            )
            return response
        except Exception as e:
            last_error = e
            # Retry on rate limits (429) or internal errors (500/503)
            err_str = str(e).lower()
            if "429" in err_str or "500" in err_str or "503" in err_str:
                wait_time = (2 ** attempt) + 1  # Exponential backoff
                print(f"  [LLM Client] Attempt {attempt+1} failed: {e}. Retrying in {wait_time}s...")
                await asyncio.sleep(wait_time)
                continue
            else:
                # Fatal error, don't retry
                break
    
    # If we get here, all retries failed or we hit a fatal error
    print(f"  [LLM Client] ERROR after {max_retries} attempts: {last_error}")
    raise last_error

# Legacy support for nodes still using get_llm (will be migrated next)
_llm_cache = {}

def get_llm(model_name: str, temperature: float = 0, timeout: int = 15):
    # Lazy import to avoid hanging during module import
    from langchain_google_vertexai import ChatVertexAI
    
    # Map old names to valid ones
    if "3.1" in model_name: 
        model_name = "gemini-2.5-flash"
    
    cache_key = f"{model_name}_{temperature}_{timeout}"
    if cache_key not in _llm_cache:
        _llm_cache[cache_key] = ChatVertexAI(
            model_name=model_name,
            project="curemate-490816",
            location="us-central1",
            temperature=temperature,
            timeout=timeout
        )
    return _llm_cache[cache_key]


def clear_cache():
    """Clear the LLM client cache (used for testing)."""
    global _llm_cache
    _llm_cache.clear()
