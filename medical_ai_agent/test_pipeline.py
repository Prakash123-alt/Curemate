#!/usr/bin/env python3
"""
Quick Test Script for Data Pipeline

This script performs a quick verification of:
1. Data source configuration
2. Database connectivity
3. Upload capability
4. RAG query functionality

Run this before executing the full pipeline to catch any setup issues early.
"""

import asyncio
import sys
import os
from pathlib import Path

# Color codes for terminal output
GREEN = '\033[92m'
RED = '\033[91m'
YELLOW = '\033[93m'
BLUE = '\033[94m'
RESET = '\033[0m'


def print_success(msg):
    print(f"{GREEN}✓{RESET} {msg}")


def print_error(msg):
    print(f"{RED}✗{RESET} {msg}")


def print_warning(msg):
    print(f"{YELLOW}⚠{RESET} {msg}")


def print_info(msg):
    print(f"{BLUE}ℹ{RESET} {msg}")


async def test_imports():
    """Test that all required packages are installed."""
    print("\n" + "="*60)
    print("TEST 1: Checking Python Dependencies")
    print("="*60)
    
    required_packages = [
        ("langchain_google_vertexai", "VertexAI embeddings"),
        ("langchain_community", "PDF loader"),
        ("langchain_text_splitters", "Text splitting"),
        ("langchain_google_cloud_sql_pg", "PostgreSQL vector store"),
        ("requests", "HTTP downloads"),
        ("tqdm", "Progress bars"),
    ]
    
    all_ok = True
    for package, description in required_packages:
        try:
            __import__(package)
            print_success(f"{package:40s} - {description}")
        except ImportError:
            print_error(f"{package:40s} - {description}")
            all_ok = False
    
    if not all_ok:
        print_error("\nSome packages are missing!")
        print_info("Install with: pip install -r requirements_data.txt")
        return False
    
    print_success("\nAll required packages installed!")
    return True


async def test_environment():
    """Test environment variables and authentication."""
    print("\n" + "="*60)
    print("TEST 2: Checking Environment Configuration")
    print("="*60)
    
    # Check database password
    if os.getenv("CUREMATE_DB_PASSWORD"):
        print_success("CUREMATE_DB_PASSWORD is set")
    else:
        print_error("CUREMATE_DB_PASSWORD is not set")
        print_info("Set with: export CUREMATE_DB_PASSWORD='your_password'")
        return False
    
    # Check Google Cloud authentication
    if os.getenv("GOOGLE_APPLICATION_CREDENTIALS") or Path.home().joinpath(
        ".config/gcloud/application_default_credentials.json"
    ).exists():
        print_success("Google Cloud authentication configured")
    else:
        print_warning("Google Cloud authentication may not be configured")
        print_info("Run: gcloud auth application-default login")
    
    print_success("\nEnvironment configuration OK!")
    return True


async def test_database_connection():
    """Test PostgreSQL database connection."""
    print("\n" + "="*60)
    print("TEST 3: Testing Database Connection")
    print("="*60)
    
    try:
        from langchain_google_cloud_sql_pg import PostgresEngine
        from medical_ai_agent.config import (
            PROJECT_ID, REGION, INSTANCE, DB_NAME, DB_USER, DB_PASSWORD
        )
        
        print_info(f"Connecting to {INSTANCE} in {REGION}...")
        
        engine = await PostgresEngine.afrom_instance(
            project_id=PROJECT_ID,
            region=REGION,
            instance=INSTANCE,
            database=DB_NAME,
            user=DB_USER,
            password=DB_PASSWORD
        )
        
        print_success(f"Connected to database: {DB_NAME} on {INSTANCE}")
        
        # Test table existence
        async with engine.connect() as conn:
            from sqlalchemy import text
            result = await conn.execute(
                text("SELECT COUNT(*) FROM aiims_guidelines")
            )
            count = result.fetchone()[0]
            print_success(f"Vector store table exists with {count} documents")
        
        return True
        
    except Exception as e:
        print_error(f"Database connection failed: {e}")
        print_info("Check your database credentials and instance status")
        return False


async def test_embeddings():
    """Test Vertex AI embeddings."""
    print("\n" + "="*60)
    print("TEST 4: Testing Vertex AI Embeddings")
    print("="*60)
    
    try:
        from langchain_google_vertexai import VertexAIEmbeddings
        from medical_ai_agent.config import EMBEDDING_MODEL
        
        print_info(f"Initializing {EMBEDDING_MODEL}...")
        embeddings = VertexAIEmbeddings(model_name=EMBEDDING_MODEL)
        
        # Test embedding generation
        test_text = "Test medical protocol for diabetes management"
        print_info("Generating test embedding...")
        embedding = await embeddings.aembed_query(test_text)
        
        print_success(f"Embeddings working! Vector size: {len(embedding)}")
        return True
        
    except Exception as e:
        print_error(f"Embeddings test failed: {e}")
        return False


async def test_data_sources():
    """Test data source configuration."""
    print("\n" + "="*60)
    print("TEST 5: Checking Data Source Configuration")
    print("="*60)
    
    try:
        from medical_ai_agent.data_sources import ALL_SOURCES
        
        print_success(f"Configured {len(ALL_SOURCES)} data sources:")
        
        for name, source in ALL_SOURCES.items():
            auth_marker = "🔒" if source.requires_auth else "🌐"
            print(f"  {auth_marker} {source.name}")
            print(f"     Priority {source.priority}: {source.description[:60]}...")
        
        return True
        
    except Exception as e:
        print_error(f"Data source configuration error: {e}")
        return False


async def test_rag_query():
    """Test RAG query functionality."""
    print("\n" + "="*60)
    print("TEST 6: Testing RAG Query (if data exists)")
    print("="*60)
    
    try:
        from medical_ai_agent.rag_query import query_aiims_guidelines
        
        # Check if we have data first
        from medical_ai_agent.upload_rag import RAGUploader
        uploader = RAGUploader()
        await uploader.initialize()
        count = await uploader.get_document_count()
        
        if count == 0:
            print_warning("No documents in vector store yet")
            print_info("Upload guidelines first: python download_and_upload.py --pipeline all")
            return True  # Not a failure, just no data yet
        
        print_info(f"Found {count} documents. Testing query...")
        
        results = await query_aiims_guidelines(
            query="What is the AIIMS protocol for treating hypoglycemia?",
            k=2
        )
        
        if results:
            print_success(f"RAG query successful! Retrieved {len(results)} guidelines")
            print_info(f"Sample result: {results[0][:150]}...")
        else:
            print_warning("Query completed but no results found")
        
        return True
        
    except Exception as e:
        print_error(f"RAG query test failed: {e}")
        return False


async def main():
    """Run all tests."""
    print("\n" + "🔬 " + "="*58)
    print("MEDICAL AI AGENT - DATA PIPELINE VERIFICATION")
    print("="*60)
    
    tests = [
        ("Dependencies", test_imports),
        ("Environment", test_environment),
        ("Database", test_database_connection),
        ("Embeddings", test_embeddings),
        ("Data Sources", test_data_sources),
        ("RAG Query", test_rag_query),
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        try:
            results[test_name] = await test_func()
        except Exception as e:
            print_error(f"Test '{test_name}' crashed: {e}")
            results[test_name] = False
    
    # Summary
    print("\n" + "="*60)
    print("TEST SUMMARY")
    print("="*60)
    
    passed = sum(1 for result in results.values() if result)
    total = len(results)
    
    for test_name, result in results.items():
        status = "PASS" if result else "FAIL"
        color = GREEN if result else RED
        print(f"{test_name:20s} {color}{status:>6s}{RESET}")
    
    print("="*60)
    print(f"Passed: {passed}/{total}")
    
    if passed == total:
        print_success("\n✅ All tests passed! You're ready to run the pipeline.")
        print_info("\nNext step: python download_and_upload.py --pipeline all")
    elif passed >= total - 1:
        print_warning("\n⚠️  Most tests passed. Review warnings above.")
        print_info("\nYou can probably proceed: python download_and_upload.py --pipeline all")
    else:
        print_error("\n❌ Multiple tests failed. Please fix issues above.")
        print_info("\nReview the error messages and fix configuration issues.")
        return 1
    
    return 0


if __name__ == "__main__":
    exit_code = asyncio.run(main())
    sys.exit(exit_code)
