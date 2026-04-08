"""
Wellness Worker — Food, Exercise, and Lifestyle Recommendation Node.

Handles wellness-related queries (diet, nutrition, exercise, lifestyle)
by searching curated medical wellness sources. Routes here when the
Planner detects is_wellness=True.
"""

import os
import asyncio
import httpx
import trafilatura
import re
from typing import Dict, Any, List
from langchain_community.utilities import GoogleSerperAPIWrapper
from langchain_community.tools import DuckDuckGoSearchResults


# Curated wellness/nutrition medical domains
WELLNESS_DOMAINS = [
    "mayoclinic.org",
    "who.int",
    "healthline.com",     # Good for general wellness, usually allows scraping
    "medicalnewstoday.com", 
    "heart.org",
    "diabetes.org",
    "nutrition.gov",
    "eatright.org",
    "webmd.com",
    "nih.gov",            # NCBI often blocks, kept as last resort
]


async def _fetch_and_extract(url: str, max_length: int = 2000) -> str:
    """Fetches a URL and extracts text content."""
    # Skip NCBI PMC for deep scraping as it frequently returns 403/Forbidden
    if "pmc.ncbi.nlm.nih.gov" in url:
        return ""

    try:
        headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
            "Accept-Language": "en-US,en;q=0.5",
            "Referer": "https://www.google.com/"
        }
        async with httpx.AsyncClient(headers=headers, timeout=12.0, follow_redirects=True) as client:
            response = await client.get(url)
            
            if response.status_code == 403:
                # Silently skip 403s without cluttering logs unless they are critical
                return ""
                
            response.raise_for_status()
            text = trafilatura.extract(response.text)
            if text:
                text = re.sub(r'\s+', ' ', text).strip()
                if len(text) > max_length:
                    text = text[:max_length] + "... [TRUNCATED]"
                return f"[Source: {url}]\n{text}\n"
    except Exception as e:
        # Only print unexpected errors, ignore standard HTTP errors
        if not isinstance(e, httpx.HTTPStatusError):
            print(f"  [Wellness Scraper Error] {url}: {e}")
    return ""


async def _search_wellness_serper(query: str) -> List[str]:
    """Search wellness-specific sources via Serper (Google)."""
    if not os.environ.get("SERPER_API_KEY"):
        return [f"[Wellness Search] SERPER_API_KEY not set. Query: {query}"]

    search = GoogleSerperAPIWrapper(k=2, type="search")
    domain_filter = " OR ".join(f"site:{d}" for d in WELLNESS_DOMAINS[:5])
    wellness_query = f"{query} {domain_filter}"

    results = []
    try:
        res = await search.aresults(wellness_query)
        if isinstance(res, dict) and "organic" in res:
            for item in res["organic"]:
                title = item.get("title", "")
                snippet = item.get("snippet", "")
                link = item.get("link", "")
                results.append(
                    f"*** WELLNESS SEARCH: {query} ***\n"
                    f"Title: {title}\nLink: {link}\nSnippet: {snippet}\n\n"
                )
    except Exception as e:
        results.append(f"Wellness Serper search error: {e}\n")

    return results


async def _search_wellness_ddg(query: str) -> List[str]:
    """Search wellness sources via DuckDuckGo."""
    results = []
    wellness_query = f"{query} nutrition diet exercise medical guidelines"

    try:
        tool = DuckDuckGoSearchResults(backend="text", max_results=3)
        res = await tool.ainvoke(wellness_query)
        if isinstance(res, str):
            results.append(f"*** WELLNESS DDG SEARCH: {query} ***\n{res}\n\n")
    except Exception as e:
        results.append(f"Wellness DDG search error: {e}\n")

    return results


async def wellness_worker_node(state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Wellness Worker: Specialized search for food, exercise, and lifestyle queries.

    Searches curated medical nutrition/fitness sources and returns
    structured wellness recommendations personalized to patient medical history.
    """
    queries = state.get("search_queries", [])
    query_text = state.get("query", "")
    patient_context = state.get("retrieved_patient_context", "")

    if not queries:
        queries = [query_text] if query_text else []

    if not queries:
        print("  [Wellness Worker] No queries to process.")
        return {"search_results": [], "wellness_results": []}

    # Enhance queries with patient medical context if available
    if patient_context:
        print(f"  [Wellness Worker] Patient medical history available - personalizing wellness advice")
        # Extract key medical conditions from patient context
        conditions = []
        if "diabetes" in patient_context.lower():
            conditions.append("diabetes")
        if "hypertension" in patient_context.lower() or "blood pressure" in patient_context.lower():
            conditions.append("hypertension")
        if "heart" in patient_context.lower() or "cardiac" in patient_context.lower():
            conditions.append("heart disease")
        if "obesity" in patient_context.lower() or "overweight" in patient_context.lower():
            conditions.append("obesity")
        if "cholesterol" in patient_context.lower():
            conditions.append("high cholesterol")
        if "kidney" in patient_context.lower() or "renal" in patient_context.lower():
            conditions.append("kidney disease")
        if "thyroid" in patient_context.lower():
            conditions.append("thyroid")
        
        # Add condition-specific context to queries
        if conditions:
            print(f"  [Wellness Worker] Detected conditions: {conditions}")
            enhanced_queries = []
            for q in queries:
                for condition in conditions:
                    enhanced_queries.append(f"{q} for {condition}")
            queries = enhanced_queries[:6]  # Limit to 6 queries total

    print(f"  [Wellness Worker] Processing {len(queries)} wellness queries...")

    # Run searches in parallel for all queries
    tasks = []
    for q in queries:
        tasks.append(_search_wellness_serper(q))
        tasks.append(_search_wellness_ddg(q))

    search_results = await asyncio.gather(*tasks, return_exceptions=True)

    all_results = []
    urls_to_scrape = []

    for result in search_results:
        if isinstance(result, Exception):
            all_results.append(f"Wellness search error: {str(result)}")
        elif isinstance(result, list):
            for item in result:
                all_results.append(item)
                urls = re.findall(r'(https?://[^\s,]+)', item)
                urls_to_scrape.extend(urls)

    # Scrape top 3 wellness URLs for deeper content
    unique_urls = list(dict.fromkeys(urls_to_scrape))
    top_urls = [url for url in unique_urls if "youtube.com" not in url][:3]

    if top_urls:
        print(f"  [Wellness Worker] Scraping {len(top_urls)} wellness sources...")
        scrape_tasks = [_fetch_and_extract(url) for url in top_urls]
        scraped = await asyncio.gather(*scrape_tasks)
        scraped_texts = [t for t in scraped if t]
        if scraped_texts:
            all_results.extend(["*** WELLNESS DEEP CONTENT ***\n"] + scraped_texts)

    print(f"  [Wellness Worker] [OK] Collected {len(all_results)} wellness results.")
    return {"search_results": all_results, "wellness_results": all_results}
