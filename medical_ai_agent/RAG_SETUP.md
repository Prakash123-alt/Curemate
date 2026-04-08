# AIIMS RAG System Setup Guide

This guide explains how to set up and use the AIIMS RAG (Retrieval-Augmented Generation) system for the Medical AI Agent.

## Overview

The RAG system converts medical PDFs (AIIMS guidelines) into searchable vector embeddings stored in PostgreSQL with pgvector extension. This enables the clinical brain to retrieve relevant medical protocols during patient assessment.

## Architecture

```
medical_ai_agent/
├── config.py              # Database and RAG configuration
├── upload_rag.py          # PDF upload script
├── rag_query.py           # RAG query utilities
├── verify_rag.py          # Verification test script
└── nodes/
    └── clinical_brain.py  # Updated to use real RAG
```

## Prerequisites

1. **Google Cloud Setup**
   - Project: `fluted-gantry-481004-f7`
   - Region: `us-central1`
   - PostgreSQL Instance: `curemate-db` (db-f1-micro)
   - Database: `postgres`

2. **Python Dependencies**
   ```bash
   pip install langchain-google-vertexai
   pip install langchain-community
   pip install langchain-text-splitters
   pip install langchain-google-cloud-sql-pg
   pip install pypdf
   ```

3. **Environment Setup**
   ```bash
   # Set your database password
   export CUREMATE_DB_PASSWORD="your_actual_password"
   
   # Authenticate with Google Cloud
   gcloud auth application-default login
   ```

## Step-by-Step Setup

### Step 1: Configure Database Password

Edit `config.py` or set environment variable:
```bash
export CUREMATE_DB_PASSWORD="your_secure_password"
```

### Step 2: Upload AIIMS PDFs

**Single PDF upload:**
```bash
python upload_rag.py aiims_hypoglycemia_protocol.pdf
```

**Batch upload (all PDFs in a directory):**
```bash
python upload_rag.py --batch /path/to/aiims_pdfs/
```

The script will:
- Load PDF pages
- Split into chunks (1000 chars, 200 overlap)
- Generate embeddings using `text-embedding-004`
- Upload to PostgreSQL in batches (50 at a time for db-f1-micro)

### Step 3: Verify RAG System

Run verification tests:
```bash
python verify_rag.py
```

This will run 5 tests:
1. Database connection
2. Vector store initialization
3. Table contents check
4. Similarity search
5. RAG query utility

### Step 4: Test RAG Queries

Quick test using the rag_query.py module:
```bash
python -c "import asyncio; from medical_ai_agent.rag_query import test_query; asyncio.run(test_query('What is the protocol for hypoglycemia?'))"
```

Or use the standalone test:
```python
python rag_query.py
```

## Configuration Parameters

### Database Settings (`config.py`)
- `PROJECT_ID`: GCP project ID
- `REGION`: GCP region
- `INSTANCE`: PostgreSQL instance name
- `DB_NAME`: Database name
- `DB_USER`: Database user
- `DB_PASSWORD`: Database password (use env variable)

### RAG Settings
- `TABLE_NAME`: "aiims_guidelines"
- `VECTOR_SIZE`: 768 (for text-embedding-004)
- `CHUNK_SIZE`: 1000 characters
- `CHUNK_OVERLAP`: 200 characters
- `EMBEDDING_MODEL`: "text-embedding-004"

### Search Settings
- `DEFAULT_K`: 3 (number of results to retrieve)
- `SIMILARITY_THRESHOLD`: 0.7 (minimum relevance score)
- `BATCH_SIZE`: 50 (upload batch size for db-f1-micro)

## Usage in Medical AI Agent

The RAG system is automatically integrated into the clinical brain workflow:

```python
from medical_ai_agent.graph import build_graph

# The aiims_rag_node will automatically query the vector store
graph = build_graph()
result = await graph.ainvoke({
    "image_path": "prescription.jpg",
    "patient_id": "P12345",
    "extracted_prescription": prescription_data,
    "patient_context": patient_context
})

# Retrieved guidelines will be in result["retrieved_guidelines"]
```

## Memory Considerations for db-f1-micro

Your instance has only 0.6 GB RAM. Follow these best practices:

1. **Upload in Batches**: Use `BATCH_SIZE=50` (default)
2. **Avoid Large PDFs**: Split large PDFs into chapters
3. **Monitor Memory**: Check Cloud SQL metrics during upload
4. **Index After Upload**: Create IVFFlat index only after all data is uploaded

## Querying the RAG System

### Direct Query
```python
from medical_ai_agent.rag_query import query_aiims_guidelines

guidelines = await query_aiims_guidelines(
    query="Hypoglycemia management protocol",
    k=3  # Get top 3 results
)
print(guidelines)
```

### In Clinical Brain Node
The `aiims_rag_node` automatically:
1. Builds a query from symptoms, medicines, and patient history
2. Queries the vector store
3. Returns formatted guidelines for the reasoning node

## Troubleshooting

### Connection Errors
```bash
# Check if instance is running
gcloud sql instances list

# Check connectivity
gcloud sql connect curemate-db --user=postgres
```

### Upload Failures
- Verify PDF path is correct
- Check file permissions
- Ensure sufficient disk space in Cloud SQL
- Monitor RAM usage (avoid uploading too many PDFs at once)

### Empty Search Results
- Verify PDFs were uploaded: Run `python verify_rag.py`
- Check table contents in PostgreSQL console
- Try broader search queries
- Lower `SIMILARITY_THRESHOLD` in config.py

### Out of Memory Errors
- Reduce `BATCH_SIZE` in config.py
- Upload PDFs one at a time
- Consider upgrading to db-g1-small for production

## Advanced: Creating Vector Index

After uploading all PDFs, create an index for faster searches:

```sql
-- Connect to PostgreSQL
-- Create IVFFlat index (adjust lists based on data size)
CREATE INDEX ON aiims_guidelines USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
```

For db-f1-micro, use fewer lists (50-100) to reduce memory during index creation.

## Sample Queries

Test the RAG system with these clinical queries:

```python
queries = [
    "What is the AIIMS protocol for a patient with blood sugar < 54 mg/dL?",
    "Treatment for hypoglycemia in diabetic patients",
    "Digoxin toxicity symptoms and management",
    "Management of acute respiratory infection",
    "Hypertension management guidelines",
    "Drug interactions between beta blockers and insulin"
]
```

## Next Steps

Would you like me to show you how to:
1. Set up the "Search" node in LangGraph for automatic RAG queries?
2. Add metadata filtering (e.g., by guideline chapter or disease category)?
3. Implement hybrid search (keyword + vector)?
4. Add caching to reduce database queries?
