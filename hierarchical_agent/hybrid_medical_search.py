"""
Hybrid Medical Search System - Google Search + API Verification

Combines Google Custom Search API for broad discovery with specialized
medical APIs (FDA, PubMed, DrugBank) for verification and accuracy.

Enhanced with:
- Rate limiting for API calls
- Response caching with TTL
- Structured logging
- Performance metrics
"""

import os
import asyncio
import aiohttp
import logging
import hashlib
import time
from typing import Dict, List, Any, Optional
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict

# Configure logging
logger = logging.getLogger(__name__)

# ── Cache Configuration ────────────────────────────────────────────────────────
CACHE_TTL_SECONDS = 300  # 5 minutes
CACHE_MAX_SIZE = 200

# ── Rate Limiting Configuration ────────────────────────────────────────────────
RATE_LIMIT_REQUESTS_PER_MINUTE = 30
RATE_LIMIT_WINDOW_SECONDS = 60


@dataclass
class CachedResult:
    """Cached search result with expiration."""
    results: List[Any]
    created_at: datetime
    
    def is_expired(self) -> bool:
        return datetime.now() > self.created_at + timedelta(seconds=CACHE_TTL_SECONDS)


class SearchCache:
    """LRU cache for search results with TTL."""
    
    def __init__(self, max_size: int = CACHE_MAX_SIZE):
        self._cache: OrderedDict[str, CachedResult] = OrderedDict()
        self._max_size = max_size
    
    def _make_key(self, query: str, search_type: str) -> str:
        return hashlib.md5(f"{query}:{search_type}".encode()).hexdigest()
    
    def get(self, query: str, search_type: str) -> Optional[List[Any]]:
        key = self._make_key(query, search_type)
        if key in self._cache:
            cached = self._cache[key]
            if not cached.is_expired():
                # Move to end (LRU)
                self._cache.move_to_end(key)
                logger.debug(f"  [Cache] HIT for query: {query[:30]}...")
                return cached.results
            else:
                # Expired - remove
                del self._cache[key]
        return None
    
    def set(self, query: str, search_type: str, results: List[Any]) -> None:
        key = self._make_key(query, search_type)
        
        # Evict oldest if at capacity
        while len(self._cache) >= self._max_size:
            self._cache.popitem(last=False)
        
        self._cache[key] = CachedResult(results=results, created_at=datetime.now())
        logger.debug(f"  [Cache] SET for query: {query[:30]}... ({len(results)} results)")
    
    def clear_expired(self) -> int:
        """Remove expired entries and return count removed."""
        expired_keys = [k for k, v in self._cache.items() if v.is_expired()]
        for key in expired_keys:
            del self._cache[key]
        return len(expired_keys)


class RateLimiter:
    """Simple rate limiter for API calls."""
    
    def __init__(self, requests_per_minute: int = RATE_LIMIT_REQUESTS_PER_MINUTE):
        self._requests_per_minute = requests_per_minute
        self._request_times: List[float] = []
        self._lock = asyncio.Lock()
    
    async def acquire(self) -> None:
        """Wait if necessary to stay within rate limits."""
        async with self._lock:
            now = time.time()
            window_start = now - RATE_LIMIT_WINDOW_SECONDS
            
            # Clean old requests
            self._request_times = [t for t in self._request_times if t > window_start]
            
            if len(self._request_times) >= self._requests_per_minute:
                # Calculate wait time
                oldest_in_window = self._request_times[0]
                wait_time = oldest_in_window + RATE_LIMIT_WINDOW_SECONDS - now
                if wait_time > 0:
                    logger.warning(f"  [RateLimiter] Throttling for {wait_time:.2f}s")
                    await asyncio.sleep(wait_time)
            
            self._request_times.append(time.time())

try:
    from ddgs import DDGS
    DDGS_AVAILABLE = True
except ImportError:
    try:
        from duckduckgo_search import DDGS
        DDGS_AVAILABLE = True
    except ImportError:
        DDGS_AVAILABLE = False

from hierarchical_agent.config import HybridSearchConfig

@dataclass
class SearchResult:
    """Unified search result structure"""
    source: str  # 'google', 'fda', 'pubmed', 'drugbank'
    title: str
    url: str
    snippet: str
    relevance_score: float
    metadata: Dict[str, Any]
    verified: bool = False
    verification_source: Optional[str] = None


class HybridMedicalSearch:
    """
    Hybrid medical search engine that combines Google Search with API verification.
    
    Enhanced with:
    - Result caching with TTL
    - Rate limiting for external APIs
    - Performance metrics tracking
    """
    
    def __init__(self):
        self.google_api_key = HybridSearchConfig.GOOGLE_SEARCH_API_KEY
        self.google_cx = HybridSearchConfig.GOOGLE_SEARCH_CX
        self.fda_api_base = HybridSearchConfig.FDA_API_BASE
        self.pubmed_api_base = HybridSearchConfig.PUBMED_API_BASE
        self.rxnav_api_base = HybridSearchConfig.RXNAV_API_BASE
        self.drugbank_api_key = HybridSearchConfig.DRUGBANK_API_KEY
        self.max_results = HybridSearchConfig.MAX_RESULTS_PER_SOURCE
        
        # Initialize cache and rate limiter
        self._cache = SearchCache()
        self._rate_limiter = RateLimiter()
        self._metrics = {
            "cache_hits": 0,
            "cache_misses": 0,
            "api_calls": 0,
            "total_search_time": 0.0
        }
        
    def get_metrics(self) -> Dict[str, Any]:
        """Return search performance metrics."""
        return {
            **self._metrics,
            "cache_size": len(self._cache._cache),
            "hit_rate": self._metrics["cache_hits"] / max(1, self._metrics["cache_hits"] + self._metrics["cache_misses"])
        }
    
    async def search(self, query: str, search_type: str = "general") -> List[SearchResult]:
        """
        Main search method that orchestrates hybrid search
        
        Args:
            query: Medical search query
            search_type: Type of search ('general', 'drug_interaction', 'fda_alert', 'pubmed')
        
        Returns:
            List of unified search results
        """
        start_time = time.time()
        
        # Check cache first
        cached_results = self._cache.get(query, search_type)
        if cached_results:
            self._metrics["cache_hits"] += 1
            logger.info(f"  [Hybrid Search] Cache HIT - returning {len(cached_results)} results")
            return cached_results
        
        self._metrics["cache_misses"] += 1
        results = []
        
        # Step 1: Web Search (Google -> DuckDuckGo fallback) for broad discovery
        await self._rate_limiter.acquire()
        self._metrics["api_calls"] += 1
        web_results = await self._web_search(query, search_type)
        results.extend(web_results)
        
        # Step 2: API verification based on search type
        if search_type == "drug_interaction" or "drug" in query.lower():
            # Try DrugBank first if key available, then fallback to RxNav
            if self.drugbank_api_key:
                api_results = await self._verify_with_drugbank(query)
                results.extend(api_results)
            
            # Always supplement with RxNav (NIH free alternative)
            rxnav_results = await self._verify_with_rxnav(query)
            results.extend(rxnav_results)
        
        if search_type == "fda_alert" or "recall" in query.lower() or "adverse" in query.lower():
            api_results = await self._verify_with_fda(query)
            results.extend(api_results)
        
        if search_type == "pubmed" or "clinical" in query.lower() or "study" in query.lower():
            api_results = await self._verify_with_pubmed(query)
            results.extend(api_results)
        
        # Step 3: Rank and deduplicate results
        ranked_results = self._rank_results(results)
        
        # Cache the results
        self._cache.set(query, search_type, ranked_results)
        
        # Track timing
        elapsed = time.time() - start_time
        self._metrics["total_search_time"] += elapsed
        logger.info(f"  [Hybrid Search] Completed in {elapsed:.2f}s with {len(ranked_results)} results")
        
        return ranked_results
    
    async def _web_search(self, query: str, search_type: str) -> List[SearchResult]:
        """
        Web search with fallback: Google Custom Search -> DuckDuckGo
        Uses medical domain optimization for better results.
        """
        # Try Google first if configured
        if self.google_api_key and self.google_cx:
            results = await self._google_search(query, search_type)
            if results:
                return results
        
        # Fallback to DuckDuckGo (free, no API key needed)
        return await self._duckduckgo_search(query, search_type)
    
    async def _duckduckgo_search(self, query: str, search_type: str) -> List[SearchResult]:
        """
        DuckDuckGo search - FREE alternative to Google Custom Search.
        No API key required, unlimited searches.
        """
        if not DDGS_AVAILABLE:
            print("  [DuckDuckGo] Library not installed. Run: pip install duckduckgo-search")
            return []
        
        # Medical domain-specific queries
        medical_sites = "site:nih.gov OR site:mayoclinic.org OR site:webmd.com OR site:drugs.com OR site:medscape.com"
        
        if search_type == "drug_interaction":
            search_query = f"{query} drug interaction {medical_sites}"
        elif search_type == "fda_alert":
            search_query = f"{query} site:fda.gov"
        elif search_type == "pubmed":
            search_query = f"{query} site:pubmed.ncbi.nlm.nih.gov OR site:nih.gov"
        else:
            search_query = f"{query} {medical_sites}"
        
        all_results = []
        
        try:
            # Run DuckDuckGo search in thread pool (it's synchronous)
            loop = asyncio.get_event_loop()
            with ThreadPoolExecutor() as executor:
                ddg_results = await loop.run_in_executor(
                    executor,
                    lambda: list(DDGS().text(search_query, max_results=10))
                )
            
            for item in ddg_results:
                # Determine domain for trust scoring
                url = item.get("href", "")
                domain = "general"
                if "nih.gov" in url:
                    domain = "nih"
                elif "fda.gov" in url:
                    domain = "fda"
                elif "pubmed" in url:
                    domain = "pubmed"
                elif "mayoclinic.org" in url:
                    domain = "mayoclinic"
                elif "drugs.com" in url:
                    domain = "drugs"
                elif "medscape.com" in url:
                    domain = "medscape"
                elif "webmd.com" in url:
                    domain = "webmd"
                
                # Higher score for authoritative medical domains
                base_score = 0.8 if domain in ["nih", "fda", "pubmed", "mayoclinic"] else 0.7
                
                result = SearchResult(
                    source="duckduckgo",
                    title=item.get("title", ""),
                    url=url,
                    snippet=item.get("body", ""),
                    relevance_score=base_score,
                    metadata={
                        "domain": domain,
                        "search_query": search_query,
                        "search_engine": "DuckDuckGo"
                    }
                )
                all_results.append(result)
            
            if all_results:
                print(f"  [DuckDuckGo] Found {len(all_results)} results")
                
        except Exception as e:
            print(f"  [DuckDuckGo Error] {e}")
        
        return all_results
    
    async def _google_search(self, query: str, search_type: str) -> List[SearchResult]:
        """
        Google Custom Search API with medical domain optimization
        """
        if not self.google_api_key or not self.google_cx:
            return []
        
        # Domain-specific queries
        domain_queries = {
            "fda": f"site:fda.gov {query}",
            "pubmed": f"site:pubmed.ncbi.nlm.nih.gov {query}",
            "drugs": f"site:drugs.com {query}",
            "medscape": f"site:medscape.com {query}",
            "nih": f"site:nih.gov {query}",
            "general": query
        }
        
        # Select relevant domains based on search type
        if search_type == "drug_interaction":
            selected_queries = [domain_queries["drugs"], domain_queries["medscape"]]
        elif search_type == "fda_alert":
            selected_queries = [domain_queries["fda"]]
        elif search_type == "pubmed":
            selected_queries = [domain_queries["pubmed"], domain_queries["nih"]]
        else:
            selected_queries = [domain_queries["fda"], domain_queries["pubmed"], domain_queries["drugs"]]
        
        all_results = []
        
        async with aiohttp.ClientSession() as session:
            for search_query in selected_queries:
                try:
                    url = "https://www.googleapis.com/customsearch/v1"
                    params = {
                        "key": self.google_api_key,
                        "cx": self.google_cx,
                        "q": search_query,
                        "num": 5
                    }
                    
                    async with session.get(url, params=params) as response:
                        if response.status == 200:
                            data = await response.json()
                            items = data.get("items", [])
                            
                            for item in items:
                                result = SearchResult(
                                    source="google",
                                    title=item.get("title", ""),
                                    url=item.get("link", ""),
                                    snippet=item.get("snippet", ""),
                                    relevance_score=0.7,  # Base score for Google results
                                    metadata={
                                        "domain": search_query.split("site:")[1].split()[0] if "site:" in search_query else "general",
                                        "search_query": search_query
                                    }
                                )
                                all_results.append(result)
                            
                            if all_results:
                                print(f"  [Google Search] Found {len(all_results)} results")
                        
                except Exception as e:
                    print(f"  [Google Search Error] {e}")
                    continue
        
        return all_results
    
    async def _verify_with_fda(self, query: str) -> List[SearchResult]:
        """
        Verify with FDA API for adverse events, recalls, and drug shortages
        """
        results = []
        
        async with aiohttp.ClientSession() as session:
            # Search for adverse events
            try:
                url = f"{self.fda_api_base}/drug/event.json"
                params = {
                    "search": f"patient.drug.medicinalproduct:{query}",
                    "limit": 5
                }
                
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        results_list = data.get("results", [])
                        
                        for result in results_list:
                            patient = result.get("patient", {})
                            drug = patient.get("drug", [{}])[0] if patient.get("drug") else {}
                            
                            result_obj = SearchResult(
                                source="fda",
                                title=f"FDA Adverse Event: {drug.get('medicinalproduct', 'Unknown')}",
                                url=f"https://api.fda.gov/drug/event.json?search={query}",
                                snippet=f"Adverse event report for {drug.get('medicinalproduct', 'Unknown')}",
                                relevance_score=0.95,  # High score for verified API data
                                metadata={
                                    "verification_source": "FDA API",
                                    "report_id": result.get("safetyreportid", ""),
                                    "reaction": patient.get("reaction", [{}])[0].get("reactionmeddrapt", "") if patient.get("reaction") else ""
                                },
                                verified=True,
                                verification_source="FDA"
                            )
                            results.append(result_obj)
            
            except Exception as e:
                print(f"  [FDA API Error] {e}")
            
            # Search for recalls
            try:
                url = f"{self.fda_api_base}/drug/enforcement.json"
                params = {
                    "search": f"product.description:{query}",
                    "limit": 5
                }
                
                async with session.get(url, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        results_list = data.get("results", [])
                        
                        for result in results_list:
                            result_obj = SearchResult(
                                source="fda",
                                title=f"FDA Recall: {result.get('product_description', 'Unknown')}",
                                url=f"https://api.fda.gov/drug/enforcement.json?search={query}",
                                snippet=f"Recall: {result.get('product_description', 'Unknown')} - {result.get('reason_for_recall', 'Unknown')}",
                                relevance_score=0.98,  # Very high score for recalls
                                metadata={
                                    "verification_source": "FDA API",
                                    "recall_date": result.get("recall_initiation_date", ""),
                                    "classification": result.get("classification", ""),
                                    "reason": result.get("reason_for_recall", "")
                                },
                                verified=True,
                                verification_source="FDA"
                            )
                            results.append(result_obj)
            
            except Exception as e:
                print(f"  [FDA Recall Error] {e}")
        
        return results
    
    async def _verify_with_pubmed(self, query: str) -> List[SearchResult]:
        """
        Verify with PubMed API for peer-reviewed medical literature
        """
        results = []
        
        async with aiohttp.ClientSession() as session:
            try:
                # Step 1: Search PubMed
                search_url = f"{self.pubmed_api_base}/esearch.fcgi"
                search_params = {
                    "db": "pubmed",
                    "term": query,
                    "retmode": "json",
                    "retmax": 5
                }
                
                async with session.get(search_url, params=search_params) as response:
                    if response.status == 200:
                        search_data = await response.json()
                        pmids = search_data.get("esearchresult", {}).get("idlist", [])
                        
                        # Step 2: Fetch summaries
                        if pmids:
                            summary_url = f"{self.pubmed_api_base}/esummary.fcgi"
                            summary_params = {
                                "db": "pubmed",
                                "id": ",".join(pmids),
                                "retmode": "json"
                            }
                            
                            async with session.get(summary_url, params=summary_params) as summary_response:
                                if summary_response.status == 200:
                                    summary_data = await summary_response.json()
                                    summaries = summary_data.get("result", {})
                                    
                                    for pmid in pmids:
                                        if pmid in summaries:
                                            article = summaries[pmid]
                                            result_obj = SearchResult(
                                                source="pubmed",
                                                title=article.get("title", "Unknown"),
                                                url=f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
                                                snippet=article.get("sortfirstauthor", "") + " et al. " + article.get("pubdate", ""),
                                                relevance_score=0.9,  # High score for peer-reviewed literature
                                                metadata={
                                                    "verification_source": "PubMed API",
                                                    "pmid": pmid,
                                                    "journal": article.get("source", ""),
                                                    "pubdate": article.get("pubdate", ""),
                                                    "authors": article.get("authors", [])
                                                },
                                                verified=True,
                                                verification_source="PubMed"
                                            )
                                            results.append(result_obj)
            
            except Exception as e:
                print(f"  [PubMed API Error] {e}")
        
        return results
    
    async def _verify_with_drugbank(self, query: str) -> List[SearchResult]:
        """
        Verify with DrugBank API for drug interactions
        """
        results = []
        
        if not self.drugbank_api_key:
            return results
        
        async with aiohttp.ClientSession() as session:
            try:
                # Search for drug
                url = "https://go.drugbank.com/drugs"
                headers = {"Authorization": f"Bearer {self.drugbank_api_key}"}
                params = {"q": query, "limit": 5}
                
                async with session.get(url, headers=headers, params=params) as response:
                    if response.status == 200:
                        data = await response.json()
                        drugs = data.get("data", [])
                        
                        for drug in drugs:
                            result_obj = SearchResult(
                                source="drugbank",
                                title=f"DrugBank: {drug.get('name', 'Unknown')}",
                                url=f"https://go.drugbank.com/drugs/{drug.get('drugbank_id', '')}",
                                snippet=f"{drug.get('description', '')[:200]}...",
                                relevance_score=0.92,  # High score for verified drug data
                                metadata={
                                    "verification_source": "DrugBank API",
                                    "drugbank_id": drug.get("drugbank_id", ""),
                                    "drug_type": drug.get("type", ""),
                                    "categories": drug.get("categories", [])
                                },
                                verified=True,
                                verification_source="DrugBank"
                            )
                            results.append(result_obj)
            
            except Exception as e:
                print(f"  [DrugBank API Error] {e}")
        
        return results

    async def _verify_with_rxnav(self, query: str) -> List[SearchResult]:
        """
        Verify with RxNav (NIH/NLM) API for drug information.
        Note: Interaction endpoints may require special access, so we provide
        drug information as a verified fallback.
        This is a FREE alternative to DrugBank.
        """
        results = []
        
        async with aiohttp.ClientSession() as session:
            try:
                # Step 1: Get RxCUI (RxNorm Identifier) for the drug name
                rxcui_url = f"{self.rxnav_api_base}/rxcui.json"
                params = {"name": query, "search": 1}
                
                async with session.get(rxcui_url, params=params) as response:
                    if response.status != 200:
                        return []
                    
                    data = await response.json()
                    id_group = data.get("idGroup", {})
                    rxcuis = id_group.get("rxnormId", [])
                    
                    if not rxcuis:
                        return []
                    
                    # Step 2: Get drug properties (this works reliably)
                    for rxcui in rxcuis[:1]: # Just first one for brevity
                        prop_url = f"{self.rxnav_api_base}/rxcui/{rxcui}/properties.json"
                        async with session.get(prop_url) as prop_resp:
                            if prop_resp.status == 200:
                                prop_data = await prop_resp.json()
                                props = prop_data.get("properties", {})
                                drug_name = props.get("name", query)
                                drug_type = props.get("tty", "Unknown")
                                
                                # Create a verified drug information result
                                result_obj = SearchResult(
                                    source="rxnav",
                                    title=f"NIH RxNav: {drug_name}",
                                    url=f"https://rxnav.nlm.nih.gov/REST/rxcui/{rxcui}/properties.json",
                                    snippet=f"RxNorm drug identifier: {rxcui} | Type: {drug_type} | Verified by NIH",
                                    relevance_score=0.93,
                                    metadata={
                                        "verification_source": "NIH RxNav API",
                                        "rxcui": rxcui,
                                        "drug_name": drug_name,
                                        "drug_type": drug_type,
                                        "note": "Drug interaction data may require additional API access"
                                    },
                                    verified=True,
                                    verification_source="NIH RxNav"
                                )
                                results.append(result_obj)
                                
                                # Step 3: Try to get interactions (may fail with 404)
                                inter_url = f"{self.rxnav_api_base}/interaction/interaction.json"
                                inter_params = {"rxcui": rxcui}
                                
                                async with session.get(inter_url, params=inter_params) as inter_resp:
                                    if inter_resp.status == 200:
                                        inter_data = await inter_resp.json()
                                        interaction_groups = inter_data.get("interactionTypeGroup", [])
                                        
                                        for group in interaction_groups:
                                            for inter_type in group.get("interactionType", []):
                                                for pair in inter_type.get("interactionPair", []):
                                                    description = pair.get("description", "No description available.")
                                                    severity = pair.get("severity", "N/A")
                                                    
                                                    result_obj = SearchResult(
                                                        source="rxnav",
                                                        title=f"NIH RxNav: Interaction for {drug_name}",
                                                        url=f"https://rxnav.nlm.nih.gov/REST/interaction/interaction.json?rxcui={rxcui}",
                                                        snippet=f"Interaction: {description} (Severity: {severity})",
                                                        relevance_score=0.94,
                                                        metadata={
                                                            "verification_source": "NIH RxNav API",
                                                            "rxcui": rxcui,
                                                            "drug_name": drug_name,
                                                            "severity": severity
                                                        },
                                                        verified=True,
                                                        verification_source="NIH RxNav"
                                                    )
                                                    results.append(result_obj)
                                    else:
                                        # Interaction endpoint not available - this is expected
                                        print(f"  [RxNav] Interaction endpoint not available for {drug_name} (using drug info instead)")
                
            except Exception as e:
                print(f"  [RxNav API Error] {e}")
        
        return results[:5] # Limit to top 5 results
    
    def _calculate_trust_score(self, result: SearchResult) -> float:
        """
        Calculate a trust score (0.0 to 1.0) based on source credibility
        """
        source_weights = {
            "fda": 1.0,
            "pubmed": 0.95,
            "rxnav": 0.95,
            "drugbank": 0.95,
            "google": 0.6  # Base for Google, will be refined by domain
        }
        
        base_score = source_weights.get(result.source, 0.5)
        
        # Refine Google results by domain
        if result.source == "google":
            domain = result.metadata.get("domain", "")
            if any(trusted in domain for trusted in ["fda.gov", "nih.gov", "cdc.gov"]):
                base_score = 0.9
            elif any(trusted in domain for trusted in ["pubmed.ncbi.nlm.nih.gov", "mayoclinic.org", "medscape.com"]):
                base_score = 0.85
            elif "drugs.com" in domain:
                base_score = 0.8
        
        return base_score

    def _rank_results(self, results: List[SearchResult]) -> List[SearchResult]:
        """
        Rank results by relevance score and trust score
        """
        for result in results:
            trust_score = self._calculate_trust_score(result)
            result.metadata["trust_score"] = trust_score
            # Combined ranking: 40% trust, 60% relevance
            result.relevance_score = (result.relevance_score * 0.6) + (trust_score * 0.4)
            
            if result.verified:
                result.relevance_score += 0.1
        
        # Sort by final relevance score
        ranked = sorted(results, key=lambda x: x.relevance_score, reverse=True)
        
        # Remove duplicates (same URL)
        seen_urls = set()
        unique_results = []
        for result in ranked:
            if result.url not in seen_urls:
                seen_urls.add(result.url)
                unique_results.append(result)
        
        # Cap to top 15 results for distillation efficiency
        return unique_results[:15]


# Singleton instance
hybrid_search = HybridMedicalSearch()


def detect_search_type(query: str) -> str:
    """
    Auto-detect search type based on query content
    """
    query_lower = query.lower()
    
    # Drug interaction detection
    drug_keywords = ["interaction", "combine", "together", "with", "mix", "contraindication"]
    if any(kw in query_lower for kw in drug_keywords):
        return "drug_interaction"
    
    # FDA alert detection
    fda_keywords = ["recall", "adverse", "warning", "alert", "fda", "shortage"]
    if any(kw in query_lower for kw in fda_keywords):
        return "fda_alert"
    
    # PubMed/research detection
    research_keywords = ["study", "research", "clinical trial", "evidence", "literature"]
    if any(kw in query_lower for kw in research_keywords):
        return "pubmed"
    
    return "general"


async def hybrid_medical_search_node(state: dict) -> dict:
    """
    LangGraph node for hybrid medical search
    
    Integrates with the existing hierarchical agent by:
    1. Taking the query from state
    2. Auto-detecting search type
    3. Running hybrid search (Google + API verification)
    4. Returning results in compatible format
    """
    query = state.get("query", "")
    search_queries = state.get("search_queries", [])
    
    # Use search_queries if available, otherwise use main query
    if search_queries:
        combined_query = " ".join(search_queries[:3])  # Combine top 3 queries
    else:
        combined_query = query
    
    # Auto-detect search type
    search_type = detect_search_type(combined_query)
    
    print(f"  [Hybrid Search] Query: {combined_query[:50]}...")
    print(f"  [Hybrid Search] Type: {search_type}")
    
    results = await hybrid_search.search(combined_query, search_type)
    
    print(f"  [Hybrid Search] Found {len(results)} results")
    
    # Count verified vs unverified
    verified_count = sum(1 for r in results if r.verified)
    print(f"  [Hybrid Search] Verified: {verified_count}/{len(results)}")
    
    # Convert to list of strings for compatibility with existing system
    result_strings = []
    for result in results:
        trust_level = "HIGH" if result.metadata.get("trust_score", 0) > 0.8 else "MEDIUM" if result.metadata.get("trust_score", 0) > 0.6 else "LOW"
        result_str = f"[{result.source.upper()}] [Trust: {trust_level}] {result.title}\n{result.snippet}\nURL: {result.url}"
        if result.verified:
            result_str += f"\n[VERIFIED] by {result.verification_source}"
        result_strings.append(result_str)
    
    return {
        "search_results": result_strings,
        "hybrid_search_metadata": [vars(r) for r in results],  # Convert to dict for serialization
        "search_type_detected": search_type
    }
