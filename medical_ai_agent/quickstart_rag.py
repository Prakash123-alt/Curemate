"""
Quick Start Example - AIIMS RAG System

This script demonstrates the complete workflow:
1. Upload a sample PDF to the vector store
2. Verify the upload
3. Query the RAG system
4. Use it in the clinical brain workflow
"""

import asyncio
import os
from pathlib import Path

# Ensure we're in the right directory
os.chdir(Path(__file__).parent)

from config import DB_PASSWORD, TABLE_NAME, INSTANCE
from rag_query import query_aiims_guidelines, AIIMSRAGRetriever


async def quick_start_demo():
    """Demonstrates the complete RAG workflow."""
    
    print("\n" + "="*70)
    print("AIIMS RAG SYSTEM - QUICK START DEMO")
    print("="*70)
    
    # Step 1: Check if RAG system is accessible
    print("\n📋 Step 1: Checking RAG System Connection...")
    print("-" * 70)
    
    try:
        retriever = await AIIMSRAGRetriever.get_instance()
        print("✓ Successfully connected to RAG system")
        print(f"  Instance: {INSTANCE}")
        print(f"  Table: {TABLE_NAME}")
    except Exception as e:
        print(f"✗ Failed to connect: {e}")
        print("\nPlease ensure:")
        print("1. Database password is set: export CUREMATE_DB_PASSWORD=your_password")
        print("2. GCP authentication: gcloud auth application-default login")
        print("3. Instance is running: gcloud sql instances list")
        return
    
    # Step 2: Test queries
    print("\n🔍 Step 2: Testing RAG Queries...")
    print("-" * 70)
    
    test_queries = [
        {
            "query": "What is the protocol for managing hypoglycemia?",
            "context": "Diabetic patient with low blood sugar"
        },
        {
            "query": "Treatment guidelines for respiratory infection with fever",
            "context": "Patient presenting with cough and fever"
        },
        {
            "query": "Digoxin toxicity management and symptoms",
            "context": "Cardiac patient reporting nausea"
        }
    ]
    
    for i, test in enumerate(test_queries, 1):
        print(f"\nQuery {i}: {test['query']}")
        print(f"Context: {test['context']}")
        print("─" * 70)
        
        try:
            result = await query_aiims_guidelines(
                query=test['query'],
                k=2  # Get top 2 results
            )
            
            if result and "No relevant" not in result:
                print("✓ Successfully retrieved guidelines")
                # Show preview
                lines = result.split('\n')
                preview = '\n'.join(lines[:10])
                print(f"\nPreview:\n{preview}")
                if len(lines) > 10:
                    print(f"\n... ({len(lines) - 10} more lines)")
            else:
                print("⚠ No relevant guidelines found")
                print("  This may indicate the table is empty.")
                print("  Please upload PDFs using: python upload_rag.py <pdf_path>")
        except Exception as e:
            print(f"✗ Query failed: {e}")
    
    # Step 3: Simulate clinical brain usage
    print("\n🧠 Step 3: Simulating Clinical Brain Workflow...")
    print("-" * 70)
    
    clinical_scenario = """
    Patient presents with:
    - Symptoms: Nausea, weakness, confusion
    - Current medicines: Digoxin 0.25mg, Aspirin 75mg
    - Medical history: Atrial Fibrillation, Hypertension
    """
    
    print("Clinical Scenario:")
    print(clinical_scenario)
    
    search_query = """
    Patient with atrial fibrillation on Digoxin presenting with nausea, 
    weakness, and confusion. Assess for potential drug toxicity and provide 
    AIIMS management protocol.
    """
    
    try:
        guidelines = await query_aiims_guidelines(
            query=search_query,
            k=3
        )
        
        print("\n✓ Retrieved Clinical Guidelines:")
        print("─" * 70)
        print(guidelines[:500] + "..." if len(guidelines) > 500 else guidelines)
        
    except Exception as e:
        print(f"✗ Clinical query failed: {e}")
    
    # Step 4: Summary and next steps
    print("\n" + "="*70)
    print("📊 DEMO SUMMARY")
    print("="*70)
    print("\n✓ RAG system is accessible")
    print("✓ Query functionality tested")
    print("✓ Clinical workflow demonstrated")
    
    print("\n📝 Next Steps:")
    print("1. Upload your AIIMS PDFs:")
    print("   python upload_rag.py aiims_hypoglycemia_protocol.pdf")
    print("\n2. Verify the upload:")
    print("   python verify_rag.py")
    print("\n3. Run the full medical AI agent:")
    print("   python main.py")
    
    print("\n💡 Tips:")
    print("- For batch upload: python upload_rag.py --batch /path/to/pdfs/")
    print("- Query directly: python rag_query.py")
    print("- Check configuration: medical_ai_agent/config.py")
    
    print("\n" + "="*70 + "\n")


async def simple_query_test(query: str):
    """Simple function to test a single query."""
    print(f"\n🔍 Query: {query}")
    print("=" * 70)
    
    try:
        result = await query_aiims_guidelines(query, k=2)
        print(result)
    except Exception as e:
        print(f"Error: {e}")
    
    print("=" * 70 + "\n")


if __name__ == "__main__":
    # Run the demo
    asyncio.run(quick_start_demo())
    
    # Uncomment to test a specific query:
    # asyncio.run(simple_query_test("What is the protocol for diabetic ketoacidosis?"))
