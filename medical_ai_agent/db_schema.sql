-- ==========================================
-- CUREMATE MVP POSTGRESQL SCHEMA (SUPABASE)
-- ==========================================

-- Enable required extensions for Vector and Fuzzy text search
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- ==========================================
-- 1. Users (The Engagement & Routing Hub)
-- ==========================================
CREATE TABLE users (
    user_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    whatsapp_number VARCHAR UNIQUE NOT NULL,
    first_name VARCHAR,
    age INT,
    gender VARCHAR,
    engagement_score INT DEFAULT 50,
    preferred_format VARCHAR,
    family_contact_number VARCHAR,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ==========================================
-- 2. Medical Profiles (The Context Layer)
-- ==========================================
CREATE TABLE medical_profiles (
    profile_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    chronic_conditions JSONB DEFAULT '[]'::jsonb,
    allergies TEXT,
    daily_exercise_opt_in BOOLEAN DEFAULT FALSE,
    updated_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ==========================================
-- 3. Medicines Master (1mg / Kaggle DB)
-- ==========================================
CREATE TABLE medicines_master (
    medicine_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    brand_name VARCHAR NOT NULL,
    composition TEXT,
    side_effects TEXT,
    substitutes JSONB DEFAULT '[]'::jsonb,
    glycemic_impact VARCHAR
);

-- Create a GiST index on brand_name to enable ultra-fast fuzzy text matching
CREATE INDEX trgm_idx_brand_name ON medicines_master USING gist (brand_name gist_trgm_ops);

-- ==========================================
-- 4. Prescriptions (The TrustNet Audit Trail)
-- ==========================================
CREATE TABLE prescriptions (
    prescription_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    image_url TEXT,
    extracted_json JSONB,
    upi_payment_status BOOLEAN DEFAULT FALSE,
    blockchain_hash VARCHAR,
    is_verified BOOLEAN DEFAULT FALSE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ==========================================
-- 5. Medication Schedules (The Dynamic Anchors)
-- ==========================================
CREATE TABLE medication_schedules (
    schedule_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    medicine_id UUID REFERENCES medicines_master(medicine_id) ON DELETE CASCADE,
    dosage VARCHAR,
    anchor_event VARCHAR,
    calculated_time TIME,
    current_streak INT DEFAULT 0
);

-- ==========================================
-- 6. Daily Health Logs (The Engine Monitor)
-- ==========================================
CREATE TABLE daily_health_logs (
    log_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    interaction_type VARCHAR,
    sentiment_flag VARCHAR,
    persona_used VARCHAR,
    timestamp TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- ==========================================
-- 7. AIIMS Guidelines (The pgvector RAG)
-- ==========================================
CREATE TABLE aiims_guidelines (
    id TEXT PRIMARY KEY,
    content TEXT,
    metadata JSONB,
    embedding VECTOR(768)
);

-- Create a vector index (HNSW) for faster queries (Cosine Similarity)
CREATE INDEX ON aiims_guidelines USING hnsw (embedding vector_cosine_ops);

-- ==========================================
-- 8. Chat History (Short-Term Episodic Memory)
-- ==========================================
CREATE TABLE chat_history (
    message_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    session_id UUID,
    role VARCHAR CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT,
    media_url TEXT,
    token_count INT,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create index to quickly pull the last 10 messages for a user's session
CREATE INDEX idx_chat_history_user_session ON chat_history (user_id, session_id, created_at DESC);

-- ==========================================
-- 9. Semantic Memory (Long-Term Fact Database)
-- ==========================================
CREATE TABLE semantic_memory (
    memory_id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    user_id UUID REFERENCES users(user_id) ON DELETE CASCADE,
    memory_category VARCHAR,
    fact_summary TEXT,
    embedding VECTOR(768),
    importance_score INT CHECK (importance_score BETWEEN 1 AND 5) DEFAULT 3,
    is_active BOOLEAN DEFAULT TRUE,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create a vector index for semantic recall queries on facts
CREATE INDEX ON semantic_memory USING hnsw (embedding vector_cosine_ops);
