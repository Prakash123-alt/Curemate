"""
Configuration for Hybrid Medical Search System

Required Environment Variables:
- GOOGLE_API_KEY: Google API key for Gemini LLM
- GOOGLE_SEARCH_API_KEY: Google Custom Search API key (optional, for enhanced search)
- GOOGLE_SEARCH_CX: Google Custom Search Engine ID (optional)
- DRUGBANK_API_KEY: DrugBank API key (optional, for drug interaction verification)

Note: FDA and PubMed APIs are free and don't require API keys.
"""

import os
from typing import Optional


class HybridSearchConfig:
    """Configuration for hybrid medical search system"""
    
    # Google Search API (optional - enhances search quality)
    GOOGLE_SEARCH_API_KEY: Optional[str] = os.getenv("GOOGLE_SEARCH_API_KEY")
    GOOGLE_SEARCH_CX: Optional[str] = os.getenv("GOOGLE_SEARCH_CX")
    
    # DrugBank API (optional - for drug interaction verification)
    DRUGBANK_API_KEY: Optional[str] = os.getenv("DRUGBANK_API_KEY")
    
    # FDA API (free, no key required)
    FDA_API_BASE: str = "https://api.fda.gov"
    
    # PubMed API (free, no key required)
    PUBMED_API_BASE: str = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
    RXNAV_API_BASE: str = "https://rxnav.nlm.nih.gov/REST"
    
    # Search configuration
    MAX_RESULTS_PER_SOURCE: int = 5
    ENABLE_GOOGLE_SEARCH: bool = bool(GOOGLE_SEARCH_API_KEY and GOOGLE_SEARCH_CX)
    ENABLE_DUCKDUCKGO: bool = True  # Always enabled (free, no API key)
    ENABLE_DRUGBANK: bool = bool(DRUGBANK_API_KEY)
    ENABLE_FDA: bool = True  # Always enabled (free API)
    ENABLE_PUBMED: bool = True  # Always enabled (free API)
    ENABLE_RXNAV: bool = True  # Always enabled (free API)
    
    @classmethod
    def get_status(cls) -> dict:
        """Return status of all API integrations"""
        return {
            "google_search": {
                "enabled": cls.ENABLE_GOOGLE_SEARCH,
                "configured": bool(cls.GOOGLE_SEARCH_API_KEY and cls.GOOGLE_SEARCH_CX)
            },
            "fda": {
                "enabled": cls.ENABLE_FDA,
                "configured": True  # No API key needed
            },
            "pubmed": {
                "enabled": cls.ENABLE_PUBMED,
                "configured": True  # No API key needed
            },
            "drugbank": {
                "enabled": cls.ENABLE_DRUGBANK,
                "configured": bool(cls.DRUGBANK_API_KEY)
            },
            "rxnav": {
                "enabled": cls.ENABLE_RXNAV,
                "configured": True  # No API key needed
            },
            "duckduckgo": {
                "enabled": cls.ENABLE_DUCKDUCKGO,
                "configured": True  # No API key needed
            }
        }


# Print configuration status on import (for debugging)
def print_config_status():
    status = HybridSearchConfig.get_status()
    print("\n=== Hybrid Medical Search Configuration ===")
    for api, info in status.items():
        status_icon = "[ON]" if info["enabled"] else "[OFF]"
        config_icon = "[YES]" if info["configured"] else "[NO]"
        print(f"  {api.upper()}: Enabled={status_icon} Configured={config_icon}")
    print("=" * 45 + "\n")
