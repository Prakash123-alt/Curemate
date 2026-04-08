import os
import asyncio
import httpx
import trafilatura
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.tools import DuckDuckGoSearchResults
from typing import Dict, Any, List
import re
from dotenv import load_dotenv
load_dotenv()

async def fetch_and_extract_text(url: str, max_length: int = 2000) -> str:
    """Fetches a URL and extracts the main text content."""
    try:
        # Avoid timeouts on very slow sites
        async with httpx.AsyncClient(timeout=10.0, follow_redirects=True) as client:
            response = await client.get(url)
            response.raise_for_status()
            text = trafilatura.extract(response.text)
            if text:
                # Clean up multiple spaces/newlines
                text = re.sub(r'\s+', ' ', text).strip()
                if len(text) > max_length:
                    text = text[:max_length] + "... [TRUNCATED]"
                return f"----------\n[Scraped Content] Source: {url}\n{text}\n----------\n"
    except Exception as e:
        print(f"  [Scraping Error] Failed to fetch {url}: {e}")
    return ""


async def execute_serper_node(state: Dict[str, Any]):
    """
    Executes a Google Search using Serper API.
    Performs both a general search and a targeted medical domain search.
    """
    query = state["single_query"]
    print(f"  [Google Search]: {query}")
    
    if not os.environ.get("SERPER_API_KEY"):
        return {"search_results": [f"*** GOOGLE SEARCH: {query} ***\nError: SERPER_API_KEY is not set.\n\n"]}
        
    search_tool = GoogleSerperAPIWrapper(k=5, type="search")
    medical_domains = "site:nih.gov OR site:mayoclinic.org OR site:who.int OR site:cdc.gov"
    medical_query = f"{query} {medical_domains}"
    
    results = []
    
    try:
        # Run general and medical searches concurrently
        gen_res, med_res = await asyncio.gather(
            search_tool.aresults(query),
            search_tool.aresults(medical_query),
            return_exceptions=True
        )
        
        for name, res in [("General", gen_res), ("Medical", med_res)]:
            if isinstance(res, dict) and "organic" in res:
                for item in res["organic"]:
                    title = item.get("title", "")
                    snippet = item.get("snippet", "")
                    link = item.get("link", "")
                    results.append(f"*** GOOGLE {name.upper()} SEARCH: {query} ***\nTitle: {title}\nLink: {link}\nSnippet: {snippet}\n\n")
            elif isinstance(res, Exception):
                results.append(f"Error performing Serper {name} search: {res}\n\n")
    except Exception as e:
        results.append(f"Error performing Google search: {e}\n\n")
        
    return {"search_results": results}


async def execute_ddg_node(state: Dict[str, Any]):
    """
    Executes a web search using DuckDuckGo.
    Uses both text (with medical keywords) and news backends.
    """
    query = state["single_query"]
    print(f"  [DuckDuckGo Search]: {query}")
    results = []
    
    text_tool = DuckDuckGoSearchResults(backend="text", max_results=3)
    news_tool = DuckDuckGoSearchResults(backend="news", max_results=3)
    
    # Append medical keywords to the text query for better relevance
    medical_query = f"{query} medical guidelines OR clinical"
    
    try:
        text_res, news_res = await asyncio.gather(
            text_tool.ainvoke(medical_query),
            news_tool.ainvoke(query),
            return_exceptions=True
        )
        
        for name, res in [("Text", text_res), ("News", news_res)]:
            if isinstance(res, str):
                results.append(f"*** DUCKDUCKGO {name.upper()} SEARCH: {query} ***\n{res}\n\n")
            elif isinstance(res, Exception):
                results.append(f"Error performing DDG {name} search: {res}\n\n")
    except Exception as e:
        results.append(f"Error performing DDG search: {e}\n\n")
        
    return {"search_results": results}


async def execute_batch_search_node(state: Dict[str, Any]):
    """
    Batch Search Worker: Execute Serper + DDG in parallel for all queries.
    Also extracts top URLs and scrapes their full text via trafilatura.
    """
    queries = state.get("search_queries", [])
    if not queries:
        print("  [Batch Search]: No queries to execute. Skipping search.")
        return {"search_results": []}
    
    print(f"  [Batch Search]: Executing {len(queries)} queries in parallel...")
    tasks = []
    for query in queries:
        tasks.append(execute_serper_node({"single_query": query}))
        tasks.append(execute_ddg_node({"single_query": query}))
    
    results = await asyncio.gather(*tasks, return_exceptions=True)
    
    all_results = []
    urls_to_scrape = []
    
    for result in results:
        if isinstance(result, Exception):
            all_results.append(f"Search error: {str(result)}")
        elif isinstance(result, dict) and "search_results" in result:
            for item in result["search_results"]:
                all_results.append(item)
                # Extract URLs using a simple regex to find links to scrape later
                urls = re.findall(r'(https?://[^\s,]+)', item)
                urls_to_scrape.extend(urls)
                
    # Deduplicate URLs while preserving order, then scrape top 3
    unique_urls = list(dict.fromkeys(urls_to_scrape))
    top_urls = [url for url in unique_urls if "youtube.com" not in url][:3]
    
    if top_urls:
        print(f"  [Web Scraper]: Fetching and extracting content from {len(top_urls)} URLs...")
        scrape_tasks = [fetch_and_extract_text(url) for url in top_urls]
        scraped_contents = await asyncio.gather(*scrape_tasks)
        
        scraped_texts = [text for text in scraped_contents if text]
        if scraped_texts:
            all_results.extend(["\n*** DEEP SCRAPED WEB CONTENT ***\n"] + scraped_texts)
            
    return {"search_results": all_results}


async def run_test():
    # Test with a sample query
    test_state = {
        "search_queries": ["What are the latest treatment guidelines for type 2 diabetes?"]
    }
    
    print("--- Testing Batch Search Node ---")
    result = await execute_batch_search_node(test_state)
    
    print("\n--- Search Results ---")
    print("\n".join(result["search_results"]))

if __name__ == "__main__":
    asyncio.run(run_test())
