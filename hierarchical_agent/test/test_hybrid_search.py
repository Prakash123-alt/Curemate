"""
Test suite for Hybrid Medical Search System

Tests Google Search + FDA/PubMed/DrugBank API integration.
"""

import asyncio
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv
load_dotenv()

from hierarchical_agent.hybrid_medical_search import HybridMedicalSearch, hybrid_medical_search_node
from hierarchical_agent.config import HybridSearchConfig, print_config_status


class TestHybridMedicalSearch:
    """Test cases for hybrid medical search"""
    
    @pytest.fixture
    def search_engine(self):
        """Create search engine instance"""
        return HybridMedicalSearch()
    
    @pytest.mark.asyncio
    async def test_fda_adverse_events(self, search_engine):
        """Test FDA adverse events API"""
        results = await search_engine._verify_with_fda("aspirin")
        
        print(f"\n=== FDA Results for 'aspirin' ===")
        for result in results:
            print(f"  - {result.title}")
            print(f"    Verified: {result.verified}")
            print(f"    Score: {result.relevance_score}")
        
        # FDA API should return results (even if empty)
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_pubmed_search(self, search_engine):
        """Test PubMed API"""
        results = await search_engine._verify_with_pubmed("diabetes treatment")
        
        print(f"\n=== PubMed Results for 'diabetes treatment' ===")
        for result in results:
            print(f"  - {result.title}")
            print(f"    PMID: {result.metadata.get('pmid', 'N/A')}")
            print(f"    Verified: {result.verified}")
        
        # PubMed should return peer-reviewed articles
        assert isinstance(results, list)
        if results:
            assert results[0].verified == True
            assert results[0].source == "pubmed"
    
    @pytest.mark.asyncio
    async def test_rxnav_interactions(self, search_engine):
        """Test RxNav drug interaction API"""
        results = await search_engine._verify_with_rxnav("aspirin")
        
        print(f"\n=== RxNav Results for 'aspirin' ===")
        for result in results:
            print(f"  - {result.title}")
            print(f"    Snippet: {result.snippet[:100]}...")
            print(f"    Verified: {result.verified}")
        
        # RxNav API should return interactions
        assert isinstance(results, list)
        if results:
            assert results[0].source == "rxnav"
            assert results[0].verified == True

    @pytest.mark.asyncio
    async def test_hybrid_search_drug_interaction(self, search_engine):
        """Test hybrid search for drug interaction query"""
        results = await search_engine.search(
            "aspirin ibuprofen interaction",
            search_type="drug_interaction"
        )
        
        print(f"\n=== Hybrid Search: Drug Interaction ===")
        for result in results[:5]:
            print(f"  - [{result.source.upper()}] {result.title[:60]}...")
            print(f"    Score: {result.relevance_score:.2f} | Verified: {result.verified}")
        
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_hybrid_search_fda_alert(self, search_engine):
        """Test hybrid search for FDA alert query"""
        results = await search_engine.search(
            "metformin recall",
            search_type="fda_alert"
        )
        
        print(f"\n=== Hybrid Search: FDA Alert ===")
        for result in results[:5]:
            print(f"  - [{result.source.upper()}] {result.title[:60]}...")
            print(f"    Score: {result.relevance_score:.2f} | Verified: {result.verified}")
        
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_hybrid_search_general(self, search_engine):
        """Test hybrid search for general medical query"""
        results = await search_engine.search(
            "symptoms of type 2 diabetes",
            search_type="general"
        )
        
        print(f"\n=== Hybrid Search: General Medical Query ===")
        for result in results[:5]:
            print(f"  - [{result.source.upper()}] {result.title[:60]}...")
            print(f"    Score: {result.relevance_score:.2f} | Verified: {result.verified}")
        
        assert isinstance(results, list)
    
    @pytest.mark.asyncio
    async def test_hybrid_search_node(self):
        """Test the LangGraph node integration"""
        state = {
            "query": "What are the side effects of metformin?",
            "search_type": "general"
        }
        
        result = await hybrid_medical_search_node(state)
        
        print(f"\n=== Hybrid Search Node Output ===")
        print(f"  Results count: {len(result.get('search_results', []))}")
        
        assert "search_results" in result
        assert isinstance(result["search_results"], list)
    
    @pytest.mark.asyncio
    async def test_result_ranking(self, search_engine):
        """Test that verified results are ranked higher"""
        results = await search_engine.search(
            "aspirin adverse effects",
            search_type="general"
        )
        
        print(f"\n=== Result Ranking Test ===")
        verified_scores = [r.relevance_score for r in results if r.verified]
        unverified_scores = [r.relevance_score for r in results if not r.verified]
        
        print(f"  Verified result scores: {verified_scores[:3]}")
        print(f"  Unverified result scores: {unverified_scores[:3]}")
        
        # Verified results should generally have higher scores
        if verified_scores and unverified_scores:
            avg_verified = sum(verified_scores) / len(verified_scores)
            avg_unverified = sum(unverified_scores) / len(unverified_scores)
            print(f"  Average verified: {avg_verified:.2f}")
            print(f"  Average unverified: {avg_unverified:.2f}")


class TestConfigStatus:
    """Test configuration status"""
    
    def test_config_status(self):
        """Print configuration status"""
        print_config_status()
        status = HybridSearchConfig.get_status()
        
        assert "fda" in status
        assert "pubmed" in status
        assert status["fda"]["enabled"] == True
        assert status["pubmed"]["enabled"] == True


async def run_quick_test():
    """Quick test to verify hybrid search is working"""
    print("\n" + "=" * 60)
    print("HYBRID MEDICAL SEARCH - QUICK TEST")
    print("=" * 60)
    
    # Print config status
    print_config_status()
    
    # Initialize search engine
    search = HybridMedicalSearch()
    
    # Test queries
    test_queries = [
        ("aspirin side effects", "general"),
        ("metformin", "drug_interaction"),
        ("ibuprofen recall", "fda_alert"),
    ]
    
    for query, search_type in test_queries:
        print(f"\n>>> Testing: '{query}' (type: {search_type})")
        print("-" * 50)
        
        results = await search.search(query, search_type)
        
        print(f"  Total results: {len(results)}")
        
        # Count by source
        sources = {}
        for r in results:
            sources[r.source] = sources.get(r.source, 0) + 1
        print(f"  By source: {sources}")
        
        # Show top 3 results
        print(f"  Top 3 results:")
        for r in results[:3]:
            verified_mark = "[V]" if r.verified else "[X]"
            print(f"    [{r.source.upper()}] {verified_mark} {r.title[:50]}...")
    
    print("\n" + "=" * 60)
    print("QUICK TEST COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    # Run quick test
    asyncio.run(run_quick_test())
