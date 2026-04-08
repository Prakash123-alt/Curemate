# AIIMS RAG System - Quick Start Guide

## 🚀 Automated Download & Upload

Your RAG system is already configured with the **exact specifications** from the instructions:
- ✅ Chunk Size: **1000 characters**
- ✅ Chunk Overlap: **200 characters**
- ✅ Embedding Model: **text-embedding-004** (768 dimensions)
- ✅ Database: **db-f1-micro** with pgvector
- ✅ Batch Size: **50** (optimized for small instance)

## 📚 Configured Data Sources

### Priority 1: Medical Guidelines (Core Treatment Protocols)
1. **AIIMS Rishikesh Standard Treatment Guidelines**
   - URL: https://aiimsrishikesh.edu.in/documents/standard-treatment-guidelines.pdf
   - Direct PDF download
   
2. **ICMR Standard Treatment Workflows (STWs)**
   - URL: https://www.icmr.gov.in/standard-treatment-workflows-stws
   - May require manual download

### Priority 2: Pharmaceutical Datasets (Drug Information)
3. **1mg Medicines Dataset** (18,000+ Indian medicines)
   - URL: https://www.kaggle.com/datasets/mukuldeshantri/1mg-medicines-order-online-dataset
   - Requires Kaggle API
   
4. **Indian Pharmaceutical Products** (Comprehensive drug database)
   - URL: https://www.kaggle.com/datasets/rishgeeky/indian-pharmaceutical-products
   - Requires Kaggle API

---

## 🎯 Quick Start - Option 1: Automated Pipeline

### Step 1: Install Dependencies
```bash
pip install -r requirements_data.txt
```

### Step 2: Set Environment Variables
```bash
# Database password (required)
export CUREMATE_DB_PASSWORD="your_password"

# Google Cloud authentication (required)
gcloud auth application-default login
```

### Step 3: Run Automated Pipeline
```bash
# Download and upload all medical guidelines
python download_and_upload.py --pipeline all

# This will:
# 1. Download AIIMS and ICMR guidelines
# 2. Upload PDFs to PostgreSQL vector store
# 3. Verify uploads with similarity search
# 4. Generate detailed report
```

### Step 4: Review Results
The pipeline generates a JSON report with:
- Downloaded files
- Upload statistics (files, chunks)
- Verification results
- Any failures or warnings

---

## 🎯 Quick Start - Option 2: Manual Step-by-Step

### Step 1A: Download Guidelines Only
```bash
# List all configured data sources
python data_sources.py --list

# Download only medical guidelines
python data_sources.py --download guidelines

# Download specific source
python data_sources.py --download aiims_rishikesh_stg
```

### Step 1B: Upload to RAG System
```bash
# Upload single PDF
python upload_rag.py path/to/guideline.pdf

# Upload all PDFs in directory
python upload_rag.py --batch data/guidelines/
```

### Step 2: Verify Upload
```bash
python verify_rag.py
```

---

## 📦 For Kaggle Datasets (Optional - Priority 2)

### Setup Kaggle API
```bash
# 1. Install Kaggle CLI
pip install kaggle

# 2. Get API token from https://www.kaggle.com/account
# 3. Place token at ~/.kaggle/kaggle.json

# 4. Download pharmaceutical datasets
python data_sources.py --download 1mg_medicines
python data_sources.py --download indian_pharma
```

These datasets contain drug information that can be used for:
- Drug interaction database enhancement
- Medicine price information
- Manufacturer details
- Generic alternatives

---

## 🔍 Testing the RAG System

### Test 1: Quick Query
```python
import asyncio
from medical_ai_agent.rag_query import test_query

# Test with medical query
asyncio.run(test_query("What is the AIIMS protocol for hypoglycemia?"))
```

### Test 2: Integration Test
```bash
# Run all verification tests
python verify_rag.py
```

### Test 3: Check Document Count
```python
import asyncio
from medical_ai_agent.upload_rag import RAGUploader

async def check():
    uploader = RAGUploader()
    await uploader.initialize()
    count = await uploader.get_document_count()
    print(f"Vector store contains {count} document chunks")

asyncio.run(check())
```

---

## 📊 Current System Specifications

| Parameter | Value | Notes |
|-----------|-------|-------|
| Chunk Size | 1000 chars | ✅ Matches specification |
| Chunk Overlap | 200 chars | ✅ Matches specification |
| Embedding Model | text-embedding-004 | ✅ Gemini 2.5 Flash compatible |
| Vector Size | 768 dimensions | ✅ For text-embedding-004 |
| Batch Size | 50 documents | ✅ Optimized for db-f1-micro |
| Database | PostgreSQL + pgvector | ✅ On GCP |
| Instance | db-f1-micro (0.6 GB RAM) | ✅ |
| Caching | Redis with LRU | ✅ 99% faster on hits |

---

## 🔧 Important Notes for db-f1-micro

Your database instance is small (0.6 GB RAM), so:

1. **Upload in batches**: Already configured (BATCH_SIZE=50)
2. **Don't upload thousands of pages at once**: Use `--batch` mode to upload one chapter/PDF at a time
3. **Index later**: Wait until all data is uploaded before creating IVFFlat index
4. **Monitor memory**: Check instance metrics during large uploads

### Create Index After Upload (Optional - For Speed)
```sql
-- Connect to database
gcloud sql connect curemate-db --user=postgres

-- Create IVFFlat index for faster searches (only after all uploads)
CREATE INDEX ON aiims_guidelines USING ivfflat (embedding vector_cosine_ops)
WITH (lists = 100);
```

---

## 🎯 Recommended Workflow

### For Production Deployment:
1. Download AIIMS Rishikesh guidelines (Priority 1)
2. Upload to RAG system
3. Verify with medical queries
4. Download ICMR workflows (may require manual)
5. Upload to RAG system
6. Test integration with clinical_brain nodes
7. (Optional) Download pharmaceutical datasets for drug info enhancement

### Quick Test (No Internet Required):
```bash
# Use mock data for testing
python -c "from medical_ai_agent.patient_data_retriever import get_mock_patient_context; print(get_mock_patient_context('TEST-001'))"
```

---

## 📝 Example: Full Pipeline Execution

```bash
# Terminal session example
$ cd f:\medcure_GDGE\medical_ai_agent

$ export CUREMATE_DB_PASSWORD="mypassword"

$ python download_and_upload.py --pipeline all
🚀 ================================================================================
AIIMS RAG SYSTEM - AUTOMATED DOWNLOAD & UPLOAD PIPELINE
================================================================================

📚 MEDICAL GUIDELINES (Priority 1 - Core Treatment Protocols)
--------------------------------------------------------------------------------
Downloading aiims_rishikesh_standard_treatment_guidelines...
✓ Downloaded successfully

Processing icmr_standard_treatment_workflows...
⚠️  Requires manual download from URL

================================================================================
STEP 2: UPLOADING TO RAG VECTOR STORE
================================================================================
Found 1 PDF file(s) to upload

Uploading: aiims_rishikesh_standard_treatment_guidelines.pdf
Loaded 150 pages from PDF.
Split into 342 chunks (size=1000, overlap=200)
Uploading batch 1/7 (50 documents)...
Uploading batch 2/7 (50 documents)...
...
✓ Successfully uploaded 342 chunks

================================================================================
STEP 3: VERIFYING UPLOADS
================================================================================
✓ Vector store contains 342 document chunks
✓ Similarity search successful - found 2 relevant documents

================================================================================
PIPELINE SUMMARY REPORT
================================================================================
Duration: 125.3 seconds
Downloaded: 1 files
Uploaded: 1 files (342 chunks)
Failed: 0 operations
Verification: success

Detailed report saved to: data/pipeline_report_20260220_143022.json
================================================================================

✅ Pipeline execution complete!
```

---

## 🔗 LangGraph Integration

The RAG system is already integrated with your clinical_brain nodes:

```python
# medical_ai_agent/nodes/clinical_brain.py

async def aiims_rag_node(state: MedicalAgentState) -> MedicalAgentState:
    """Retrieves AIIMS guidelines relevant to the patient's query."""
    from medical_ai_agent.rag_query import get_aiims_rag_retriever
    
    # Get RAG retriever with caching
    retriever = await get_aiims_rag_retriever()
    
    # Search for relevant guidelines
    results = await retriever.search(state["user_query"], k=3)
    
    # Add to state
    state["aiims_guidelines"] = results
    return state
```

The RAG retriever automatically:
- ✅ Queries PostgreSQL vector store
- ✅ Uses semantic similarity search
- ✅ Caches results in Redis (99% faster on repeat queries)
- ✅ Returns top-k most relevant protocols

---

## 🆘 Troubleshooting

### Issue: Download fails
**Solution**: Some URLs may require manual download. Check logs and download manually to `data/guidelines/` folder.

### Issue: Kaggle API not working
**Solution**: Setup Kaggle API token: https://www.kaggle.com/docs/api

### Issue: Database connection failed
**Solution**: Check environment variable and instance status:
```bash
echo $CUREMATE_DB_PASSWORD
gcloud sql instances describe curemate-db
```

### Issue: Out of memory during upload
**Solution**: Reduce BATCH_SIZE in config.py from 50 to 25 or 10.

---

## 📚 Related Documentation

- [RAG_SETUP.md](RAG_SETUP.md) - Detailed RAG system documentation
- [DATABASE_SETUP.md](DATABASE_SETUP.md) - Database configuration
- [PRODUCTION_READY.md](PRODUCTION_READY.md) - Production deployment guide

---

## ✅ You're Ready!

Your AIIMS RAG system is configured and ready to ingest medical guidelines. Just run:

```bash
python download_and_upload.py --pipeline all
```

This will download, upload, and verify the medical guidelines automatically! 🚀
