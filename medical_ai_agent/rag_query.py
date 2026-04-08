"""
RAG Query Utility

Provides a reusable interface for querying the AIIMS guidelines vector store.
Used by the clinical_brain nodes to retrieve relevant medical protocols.

NOW WITH CACHING:
- Redis-based caching for faster repeated queries
- LRU eviction to manage memory
- Configurable TTL for cache entries
"""

import asyncio
import logging
from typing import List, Optional
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_google_cloud_sql_pg import PostgresEngine, PostgresVectorStore
from langchain_core.documents import Document

from medical_ai_agent.config import (
    PROJECT_ID, REGION, INSTANCE, DB_NAME, DB_USER, DB_PASSWORD,
    TABLE_NAME, VECTOR_SIZE, EMBEDDING_MODEL, DEFAULT_K, SIMILARITY_THRESHOLD,
    REDIS_CACHE_ENABLED, REDIS_TTL
)
from medical_ai_agent.rag_cache import get_rag_cache

logger = logging.getLogger(__name__)


class AIIMSRAGRetriever:
    """Handles queries to the AIIMS guidelines vector store with caching."""
    
    _instance = None
    _initialized = False
    
    def __init__(self):
        self.engine = None
        self.vectorstore = None
        self.embeddings = None
        self.cache = None
    
    @classmethod
    async def get_instance(cls):
        """Singleton pattern to reuse the connection."""
        if cls._instance is None:
            cls._instance = cls()
            await cls._instance.initialize()
        return cls._instance
    
    async def initialize(self):
        """Initialize database connection, vector store, and cache."""
        if self._initialized:
            return
        
        logger.info("Initializing AIIMS RAG retriever with caching...")
        
        try:
            # Initialize the PostgreSQL Engine
            self.engine = await PostgresEngine.afrom_instance(
                project_id=PROJECT_ID,
                region=REGION,
                instance=INSTANCE,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD
            )
            
            # Initialize embeddings
            self.embeddings = VertexAIEmbeddings(model_name=EMBEDDING_MODEL)
            
            # Connect to existing vector store
            self.vectorstore = await PostgresVectorStore.create(
                engine=self.engine,
                embedding_service=self.embeddings,
                table_name=TABLE_NAME,
            )
            
            # Initialize cache
            self.cache = get_rag_cache(enabled=REDIS_CACHE_ENABLED)
            
            self._initialized = True
            cache_status = "enabled" if self.cache.enabled else "disabled"
            logger.info(f"AIIMS RAG retriever initialized successfully. Cache: {cache_status}")
            
        except Exception as e:
            logger.error(f"Failed to initialize AIIMS RAG retriever: {e}")
            raise
    
    async def search(
        self, 
        query: str, 
        k: int = DEFAULT_K,
        filter_metadata: Optional[dict] = None
    ) -> List[Document]:
        """
        Perform similarity search on the AIIMS guidelines with caching.
        
        Args:
            query: The search query (symptoms, medicines, clinical context)
            k: Number of results to return
            filter_metadata: Optional metadata filters (e.g., {"guideline_type": "AIIMS"})
        
        Returns:
            List of relevant Document objects with content and metadata
        """
        if not self._initialized:
            await self.initialize()
        
        # Try cache first
        if self.cache and self.cache.enabled:
            cached_results = self.cache.get(query, k, filter_metadata)
            if cached_results:
                # Reconstruct Document objects from cached data
                return [
                    Document(
                        page_content=doc_data["page_content"],
                        metadata=doc_data["metadata"]
                    )
                    for doc_data in cached_results
                ]
        
        logger.info(f"Searching AIIMS guidelines: '{query[:100]}...'")
        
        try:
            results = await self.vectorstore.asimilarity_search(
                query=query,
                k=k,
                filter=filter_metadata
            )
            
            logger.info(f"Found {len(results)} relevant guideline chunks.")
            
            # Cache the results
            if self.cache and self.cache.enabled and results:
                # Serialize documents for caching
                cached_data = [
                    {
                        "page_content": doc.page_content,
                        "metadata": doc.metadata
                    }
                    for doc in results
                ]
                self.cache.set(query, cached_data, k, filter_metadata, ttl=REDIS_TTL)
            
            return results
            
        except Exception as e:
            logger.error(f"RAG search failed: {e}")
            return []
    
    async def search_with_scores(
        self, 
        query: str, 
        k: int = DEFAULT_K,
        filter_metadata: Optional[dict] = None
    ) -> List[tuple[Document, float]]:
        """
        Perform similarity search with relevance scores.
        
        Args:
            query: The search query
            k: Number of results to return
            filter_metadata: Optional metadata filters
        
        Returns:
            List of tuples (Document, similarity_score)
        """
        if not self._initialized:
            await self.initialize()
        
        logger.info(f"Searching AIIMS guidelines with scores: '{query[:100]}...'")
        
        try:
            results = await self.vectorstore.asimilarity_search_with_score(
                query=query,
                k=k,
                filter=filter_metadata
            )
            
            # Filter by similarity threshold
            filtered_results = [
                (doc, score) for doc, score in results 
                if score >= SIMILARITY_THRESHOLD
            ]
            
            logger.info(
                f"Found {len(filtered_results)} relevant chunks "
                f"(threshold={SIMILARITY_THRESHOLD})"
            )
            return filtered_results
            
        except Exception as e:
            logger.error(f"RAG search with scores failed: {e}")
            return []
    
    async def format_retrieved_context(self, documents: List[Document]) -> str:
        """
        Format retrieved documents into a readable context string.
        
        Args:
            documents: List of retrieved documents
        
        Returns:
            Formatted string with all relevant guidelines
        """
        if not documents:
            return "No relevant AIIMS guidelines found."
        
        context_parts = []
        for i, doc in enumerate(documents, 1):
            source = doc.metadata.get("source_file", "Unknown")
            page = doc.metadata.get("page", "N/A")
            
            context_parts.append(
                f"[Guideline {i}] (Source: {source}, Page: {page})\n"
                f"{doc.page_content}\n"
            )
        
        return "\n".join(context_parts)
    
    async def close(self):
        """Close database connections."""
        if self.engine:
            logger.info("Closing RAG retriever connections...")
            # PostgresEngine typically manages connections automatically
            self._initialized = False


# Convenience functions for direct use
async def query_aiims_guidelines(
    query: str, 
    k: int = DEFAULT_K,
    return_formatted: bool = True
) -> str:
    """
    Convenience function to query AIIMS guidelines.
    
    Args:
        query: Search query
        k: Number of results
        return_formatted: If True, return formatted string; else return raw documents
    
    Returns:
        Formatted guidelines string or raw documents
    """
    retriever = await AIIMSRAGRetriever.get_instance()
    documents = await retriever.search(query, k=k)
    
    if return_formatted:
        return await retriever.format_retrieved_context(documents)
    return documents


async def test_query(query: str):
    """Test function to verify RAG is working."""
    print(f"\n{'='*60}")
    print(f"Testing Query: {query}")
    print(f"{'='*60}\n")
    
    result = await query_aiims_guidelines(query, k=2)
    print(result)
    print(f"\n{'='*60}\n")


if __name__ == "__main__":
    # Test the RAG retriever
    test_queries = [
        "What is the AIIMS protocol for a patient with blood sugar < 54 mg/dL?",
        "Treatment for hypoglycemia in diabetic patients",
        "Digoxin toxicity symptoms and management"
    ]
    
    async def main():
        for query in test_queries:
            await test_query(query)
    
    asyncio.run(main())
