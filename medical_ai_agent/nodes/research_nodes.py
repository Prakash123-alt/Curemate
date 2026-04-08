"""
Research Node for the Gemini Search Tool execution.

- researcher_node: Google Search API (with DuckDuckGo fallback)
"""
import logging
import os
import warnings
from langchain_core.messages import SystemMessage, HumanMessage
from medical_ai_agent.state import AgentState
from medical_ai_agent.llm_utils import get_gemini_llm, invoke_with_retry
from medical_ai_agent.config import config
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type

def run_search_with_retry(search_obj, query):
    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(min=2, max=10),
        retry=retry_if_exception_type((Exception,)),
        before_sleep=lambda retry_state: logger.warning(
            f"Retrying Search call (attempt {retry_state.attempt_number})..."
        )
    )
    def _run():
        if hasattr(search_obj, 'invoke'):
            return search_obj.invoke(query)
        return search_obj.run(query)
    return _run()
warnings.filterwarnings("ignore", module="curl_cffi")

logger = logging.getLogger(__name__)

MAX_RESEARCH_ITERATIONS = 3  # Prevent infinite search loops


def researcher_node(state: AgentState):
    """
    Layer 2: The Researcher.
    Triggered when DeepSeek R1 outputs a <search> tag.
    Uses Google Search API (primary) with DuckDuckGo fallback.
    """
    print("--- LAYER 2: THE RESEARCHER (Google Search + DDG Fallback) ---")
    query = state.get("research_query")
    iteration = state.get("research_iteration_count", 0)
    
    if not query:
        print("No research query provided. Routing back.")
        return {"requires_research": False}
        
    # Robustly ensure query is a string (LLM sometimes hallucinates nested dicts for tool calls)
    if isinstance(query, dict):
        query = query.get("query", query.get("keyword", str(query)))
    query = str(query)
    
    # Safety: prevent infinite search loops
    if iteration >= MAX_RESEARCH_ITERATIONS:
        print(f"⚠️ Max research iterations ({MAX_RESEARCH_ITERATIONS}) reached. Stopping search loop.")
        return {
            "research_results": f"[Search limit reached after {iteration} attempts. Proceeding with available information.]",
            "requires_research": False,
        }
        
    print(f"Research iteration {iteration + 1}/{MAX_RESEARCH_ITERATIONS}")
    print(f"Searching for: '{query}'")
    
    search_result = ""
    search_source = ""
    
    # Primary: Serper (Google Search)
    serper_api_key = config.SERPER_API_KEY
    
    if serper_api_key:
        try:
            from langchain_community.utilities import GoogleSerperAPIWrapper
            search = GoogleSerperAPIWrapper(serper_api_key=serper_api_key)
            search_result = run_search_with_retry(search, query)
            search_source = "Serper (Google)"
            print(f"✅ Serper results retrieved. Length: {len(search_result)}")
        except ImportError:
            print("⚠️ Dependencies for GoogleSerperAPIWrapper not installed. Falling back to DuckDuckGo.")
        except Exception as e:
            logger.warning(f"Serper Search failed: {e}. Falling back to DuckDuckGo.")
    
    # Fallback: DuckDuckGo (free, no API key needed)
    if not search_result:
        try:
            from langchain_community.tools import DuckDuckGoSearchRun
            search = DuckDuckGoSearchRun()
            search_result = run_search_with_retry(search, query)
            search_source = "DuckDuckGo"
            print(f"✅ DuckDuckGo results retrieved. Length: {len(search_result)}")
        except Exception as e:
            logger.error(f"DuckDuckGo also failed: {e}")
            search_result = f"[Search unavailable. Error: {str(e)}]"
            search_source = "Error"
    
    print(f"Search source: {search_source}")
    
    return {
        "research_results": f"[Source: {search_source}]\n{search_result}",
        "research_iteration_count": iteration + 1,
        "requires_research": False,  # Clear the flag so reasoning doesn't loop back immediately
    }

