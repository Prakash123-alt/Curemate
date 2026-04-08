"""
RAG System Verification Script

This script helps verify that the AIIMS RAG system is working correctly
after uploading PDFs. It tests:
1. Database connection
2. Vector store initialization
3. Similarity search functionality
4. Retrieved content quality

Usage:
    python verify_rag.py
"""

import asyncio
import sys
from typing import List
from langchain_google_vertexai import VertexAIEmbeddings
from langchain_google_cloud_sql_pg import PostgresEngine, PostgresVectorStore
from langchain_core.documents import Document

from medical_ai_agent.config import (
    PROJECT_ID, REGION, INSTANCE, DB_NAME, DB_USER, DB_PASSWORD,
    TABLE_NAME, VECTOR_SIZE, EMBEDDING_MODEL
)
from medical_ai_agent.rag_query import query_aiims_guidelines, AIIMSRAGRetriever


class RAGVerifier:
    """Verification tests for the RAG system."""
    
    def __init__(self):
        self.engine = None
        self.vectorstore = None
        self.embeddings = None
        self.test_queries = [
            "What is the AIIMS protocol for a patient with blood sugar < 54 mg/dL?",
            "Treatment guidelines for hypoglycemia in diabetic patients",
            "Digoxin toxicity symptoms and management protocol",
            "Management of acute respiratory infection with fever and cough",
            "Hypertension management in elderly patients"
        ]
    
    async def test_connection(self) -> bool:
        """Test 1: Database connection."""
        print("\n" + "="*70)
        print("TEST 1: Database Connection")
        print("="*70)
        
        try:
            print(f"Connecting to {INSTANCE} in {REGION}...")
            self.engine = await PostgresEngine.afrom_instance(
                project_id=PROJECT_ID,
                region=REGION,
                instance=INSTANCE,
                database=DB_NAME,
                user=DB_USER,
                password=DB_PASSWORD
            )
            print("✓ Successfully connected to PostgreSQL instance")
            return True
        except Exception as e:
            print(f"✗ Connection failed: {e}")
            return False
    
    async def test_vectorstore_init(self) -> bool:
        """Test 2: Vector store initialization."""
        print("\n" + "="*70)
        print("TEST 2: Vector Store Initialization")
        print("="*70)
        
        try:
            print(f"Initializing embeddings model: {EMBEDDING_MODEL}")
            self.embeddings = VertexAIEmbeddings(model_name=EMBEDDING_MODEL)
            print("✓ Embeddings model initialized")
            
            print(f"Connecting to vector store table: {TABLE_NAME}")
            self.vectorstore = await PostgresVectorStore.create(
                engine=self.engine,
                embedding_service=self.embeddings,
                table_name=TABLE_NAME,
            )
            print("✓ Vector store initialized successfully")
            return True
        except Exception as e:
            print(f"✗ Vector store initialization failed: {e}")
            return False
    
    async def test_table_contents(self) -> bool:
        """Test 3: Check if table has documents."""
        print("\n" + "="*70)
        print("TEST 3: Table Contents Check")
        print("="*70)
        
        try:
            # Try a simple search to see if we get any results
            results = await self.vectorstore.asimilarity_search(
                "medical protocol",
                k=1
            )
            
            if len(results) > 0:
                print(f"✓ Table contains documents (found {len(results)} result)")
                print(f"\nSample document:")
                print(f"  Source: {results[0].metadata.get('source_file', 'Unknown')}")
                print(f"  Content preview: {results[0].page_content[:150]}...")
                return True
            else:
                print("✗ Table appears to be empty. Please upload PDFs first.")
                print("\nTo upload PDFs, run:")
                print("  python upload_rag.py <path_to_pdf>")
                return False
        except Exception as e:
            print(f"✗ Failed to query table: {e}")
            return False
    
    async def test_similarity_search(self) -> bool:
        """Test 4: Run similarity searches with test queries."""
        print("\n" + "="*70)
        print("TEST 4: Similarity Search")
        print("="*70)
        
        all_passed = True
        
        for i, query in enumerate(self.test_queries, 1):
            print(f"\nQuery {i}: {query}")
            print("-" * 70)
            
            try:
                results = await self.vectorstore.asimilarity_search(
                    query=query,
                    k=2
                )
                
                if len(results) > 0:
                    print(f"✓ Found {len(results)} relevant document(s)")
                    
                    for j, doc in enumerate(results, 1):
                        source = doc.metadata.get('source_file', 'Unknown')
                        page = doc.metadata.get('page', 'N/A')
                        print(f"\n  Result {j}:")
                        print(f"    Source: {source} (Page {page})")
                        print(f"    Content: {doc.page_content[:200]}...")
                else:
                    print(f"⚠ No results found for this query")
                    all_passed = False
                    
            except Exception as e:
                print(f"✗ Search failed: {e}")
                all_passed = False
        
        return all_passed
    
    async def test_rag_query_utility(self) -> bool:
        """Test 5: Test the RAG query utility function."""
        print("\n" + "="*70)
        print("TEST 5: RAG Query Utility")
        print("="*70)
        
        try:
            query = "Protocol for managing diabetic emergencies"
            print(f"Testing query: {query}\n")
            
            result = await query_aiims_guidelines(query, k=2)
            
            if result and "No relevant" not in result:
                print("✓ RAG query utility working correctly")
                print(f"\nFormatted result preview:")
                print(result[:500] + "..." if len(result) > 500 else result)
                return True
            else:
                print("⚠ RAG query returned no relevant guidelines")
                return False
                
        except Exception as e:
            print(f"✗ RAG query utility failed: {e}")
            return False
    
    async def run_all_tests(self):
        """Run all verification tests."""
        print("\n" + "="*70)
        print("AIIMS RAG SYSTEM VERIFICATION")
        print("="*70)
        print(f"Instance: {INSTANCE}")
        print(f"Database: {DB_NAME}")
        print(f"Table: {TABLE_NAME}")
        print(f"Embedding Model: {EMBEDDING_MODEL}")
        
        results = []
        
        # Test 1: Connection
        results.append(("Database Connection", await self.test_connection()))
        
        if not results[-1][1]:
            print("\n❌ Cannot proceed without database connection.")
            return False
        
        # Test 2: Vector Store
        results.append(("Vector Store Init", await self.test_vectorstore_init()))
        
        if not results[-1][1]:
            print("\n❌ Cannot proceed without vector store.")
            return False
        
        # Test 3: Table Contents
        results.append(("Table Contents", await self.test_table_contents()))
        
        # Test 4: Similarity Search
        results.append(("Similarity Search", await self.test_similarity_search()))
        
        # Test 5: RAG Query Utility
        results.append(("RAG Query Utility", await self.test_rag_query_utility()))
        
        # Print summary
        print("\n" + "="*70)
        print("VERIFICATION SUMMARY")
        print("="*70)
        
        for test_name, passed in results:
            status = "✓ PASS" if passed else "✗ FAIL"
            print(f"{test_name:.<50} {status}")
        
        all_passed = all(result[1] for result in results)
        
        print("\n" + "="*70)
        if all_passed:
            print("🎉 ALL TESTS PASSED! RAG system is ready to use.")
        else:
            print("⚠️  SOME TESTS FAILED. Please review the output above.")
        print("="*70 + "\n")
        
        return all_passed


async def main():
    """Main entry point."""
    verifier = RAGVerifier()
    success = await verifier.run_all_tests()
    
    if not success:
        sys.exit(1)


if __name__ == "__main__":
    asyncio.run(main())
