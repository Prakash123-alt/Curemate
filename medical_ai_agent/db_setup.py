import os
import csv
import psycopg2
import psycopg2.extras
import json
from pgvector.psycopg2 import register_vector
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_vertexai import VertexAIEmbeddings
from dotenv import load_dotenv

load_dotenv()

PG_URI = os.getenv("PG_URI", "postgresql://postgres:mysecretpassword@localhost:5432/postgres")
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "dataset")

def init_postgres():
    """Initializes the PostgreSQL database with the pgvector schema."""
    import uuid
    print(f"Initializing PostgreSQL database at {PG_URI}...")
    
    conn = psycopg2.connect(PG_URI)
    conn.autocommit = True
    cursor = conn.cursor()
    
    # Enable pgvector extension
    cursor.execute('CREATE EXTENSION IF NOT EXISTS vector;')
    register_vector(conn)
    
    # 1. Users
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            user_id TEXT PRIMARY KEY,
            whatsapp_number TEXT UNIQUE NOT NULL,
            first_name TEXT,
            age INTEGER,
            gender TEXT,
            engagement_score INTEGER DEFAULT 50,
            preferred_format TEXT,
            family_contact_number TEXT,
            onboarding_step INTEGER DEFAULT 1,
            persona_type TEXT DEFAULT 'Coach',
            negative_sentiment_flag BOOLEAN DEFAULT FALSE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # Check and add columns for legacy migrations (Phase 10)
    try:
        cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS engagement_score INTEGER DEFAULT 50")
        cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS preferred_format TEXT")
        cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS family_contact_number TEXT")
        cursor.execute("ALTER TABLE users ADD COLUMN IF NOT EXISTS negative_sentiment_flag BOOLEAN DEFAULT FALSE")
    except Exception as e:
        print(f"User table migration error: {e}")
        
    # 2. Medical Profiles
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS medical_profiles (
            profile_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            chronic_conditions TEXT DEFAULT '[]',
            allergies TEXT,
            daily_exercise_opt_in BOOLEAN DEFAULT FALSE,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 3. Medicines Master
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS medicines_master (
            medicine_id TEXT PRIMARY KEY,
            brand_name TEXT NOT NULL,
            composition TEXT,
            side_effects TEXT,
            substitutes TEXT DEFAULT '[]',
            glycemic_impact TEXT
        )
    ''')

    # 4. Prescriptions
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS prescriptions (
            prescription_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            image_url TEXT,
            extracted_json TEXT,
            upi_payment_status BOOLEAN DEFAULT FALSE,
            blockchain_hash TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 5. Medication Schedules
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS medication_schedules (
            schedule_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            medicine_id TEXT REFERENCES medicines_master(medicine_id) ON DELETE CASCADE,
            dosage TEXT,
            anchor_event TEXT,
            calculated_time TEXT,
            current_streak INTEGER DEFAULT 0
        )
    ''')

    # 6. Daily Health Logs
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS daily_health_logs (
            log_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            interaction_type TEXT,
            sentiment_flag TEXT,
            persona_used TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # 7. Interaction Logs (For Anchor Calculations)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS interaction_logs (
            log_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            interaction_type TEXT,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # 8. Chat History (Short-Term Memory)
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS chat_history (
            message_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            session_id TEXT,
            role TEXT CHECK (role IN ('user', 'assistant', 'system')),
            content TEXT,
            media_url TEXT,
            token_count INTEGER,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 9. Semantic Memory (Long-Term Fact Database)
    # Using 768 dimensions for models/text-embedding-004
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS semantic_memory (
            memory_id TEXT PRIMARY KEY,
            user_id TEXT REFERENCES users(user_id) ON DELETE CASCADE,
            memory_category TEXT,
            fact_summary TEXT,
            embedding vector(768),
            importance_score INTEGER DEFAULT 3,
            is_active BOOLEAN DEFAULT TRUE,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    
    # 10. AIIMS Guidelines
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS aiims_guidelines (
            id TEXT PRIMARY KEY,
            content TEXT,
            metadata JSONB,
            embedding vector(768)
        )
    ''')
    
    # Load Medicines Dataset
    csv_path = os.path.join(DATASET_DIR, "Extensive_A_Z_medicines_dataset_of_India.csv")
    if os.path.exists(csv_path):
        print(f"Loading real medicines dataset from {csv_path} (this may take a few seconds)...")
        medicine_data = []
        with open(csv_path, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            next(reader, None) # skip header
            for row in reader:
                if len(row) > 5:
                    brand_name = row[1].strip()
                    composition = row[5].strip()
                    if brand_name:
                        medicine_data.append((str(uuid.uuid4()), brand_name, composition))
        
        # Check if already seeded partly
        cursor.execute("SELECT COUNT(*) FROM medicines_master")
        if cursor.fetchone()[0] == 0:
            psycopg2.extras.execute_batch(cursor, '''
                INSERT INTO medicines_master (medicine_id, brand_name, composition)
                VALUES (%s, %s, %s) ON CONFLICT DO NOTHING
            ''', medicine_data)
            print(f"Loaded {len(medicine_data)} medicines from Kaggle dataset into PostgreSQL schema.")
        else:
            print("Medicines master already populated.")
    else:
        print("Kaggle dataset not found. Skipping medicine seeding.")

    # Maintain old tables for backward compatibility with the MVP nodes for now
    cursor.execute('''CREATE TABLE IF NOT EXISTS patients (patient_id TEXT PRIMARY KEY, name TEXT, chronic_conditions TEXT, allergies TEXT)''')
    cursor.execute('''CREATE TABLE IF NOT EXISTS medicines (id SERIAL PRIMARY KEY, name TEXT UNIQUE, type TEXT)''')
    
    print("Postgres schema initialization complete.")
    conn.close()

# --- Noise filtering for AIIMS Guidelines ingestion ---
NOISE_KEYWORDS = [
    "standard treatment guidelines", "first edition", "second edition",
    "message from", "preface", "foreword", "acknowledgement", "acknowledgment",
    "table of contents", "contents", "index", "copyright", "all rights reserved",
    "disclaimer", "published by", "printing", "isbn", "contributors",
    "committee", "abbreviations used", "list of abbreviations",
]
MIN_CHUNK_WORDS = 30  # Skip very short chunks (headers, page numbers)

def _is_noisy_chunk(text: str) -> bool:
    """Returns True if a chunk is administrative/non-clinical noise."""
    text_lower = text.lower().strip()
    word_count = len(text_lower.split())
    if word_count < MIN_CHUNK_WORDS:
        return True
    # Only flag keyword matches in short-ish chunks to avoid false positives
    # on genuine clinical content that might mention "contents" in passing
    for keyword in NOISE_KEYWORDS:
        if keyword in text_lower and word_count < 80:
            return True
    return False


def init_aiims_guidelines():
    """Initializes pgvector with AIIMS Guidelines documents using Gemini embeddings.
    Filters out noisy administrative pages (preface, ToC, copyright, etc.) before embedding.
    """
    print("Initializing AIIMS Guidelines into pgvector...")
    
    conn = psycopg2.connect(PG_URI)
    conn.autocommit = True
    cursor = conn.cursor()
    register_vector(conn)
    
    cursor.execute("SELECT COUNT(*) FROM aiims_guidelines")
    if cursor.fetchone()[0] > 0:
        print("Real AIIMS guidelines already exist in PostgreSQL pgvector.")
        conn.close()
        return

    pdf_path = os.path.join(DATASET_DIR, "standard-treatment-guidelines.pdf")
    if not os.path.exists(pdf_path):
        print("AIIMS PDF not found. Skipping pgvector guidelines seeding.")
        conn.close()
        return

    print(f"Loading real AIIMS guidelines from {pdf_path} (this may take a minute)...")
    loader = PyMuPDFLoader(pdf_path)
    pages = loader.load()
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    docs = text_splitter.split_documents(pages)
    
    embeddings = VertexAIEmbeddings(model_name="text-embedding-004")
    
    # We embed texts in small batches and catch errors
    total_skipped = 0
    total_embedded = 0
    batch_size = 10
    for i in range(0, len(docs), batch_size):
        batch = docs[i:i+batch_size]
        # Filter out noisy chunks before embedding
        clean_batch = [(d, d.page_content) for d in batch 
                       if d.page_content.strip() and not _is_noisy_chunk(d.page_content)]
        skipped = len(batch) - len(clean_batch)
        total_skipped += skipped
        
        if not clean_batch:
            continue
        
        texts = [text for _, text in clean_batch]
        metadatas = [json.dumps(d.metadata) for d, _ in clean_batch]
        ids = [f"aiims_doc_{i+j}" for j in range(len(clean_batch))]
        
        print(f"Embedding batch {i//batch_size + 1}/{(len(docs)//batch_size)+1} ({len(texts)} chunks, {skipped} skipped)...")
        try:
            vectors = embeddings.embed_documents(texts)
            records = list(zip(ids, texts, metadatas, vectors))
            psycopg2.extras.execute_batch(cursor, '''
                INSERT INTO aiims_guidelines (id, content, metadata, embedding) 
                VALUES (%s, %s, %s, %s) ON CONFLICT DO NOTHING
            ''', records)
            total_embedded += len(records)
        except Exception as e:
            print(f"Failed to embed batch: {e}")
            continue
        
    print(f"Loaded {total_embedded} clinical chunks from AIIMS PDF (skipped {total_skipped} noisy chunks).")
    conn.close()

if __name__ == "__main__":
    init_postgres()
    init_aiims_guidelines()
