-- Patient Data Database Schema
-- 
-- This schema supports the Medical AI Agent's patient data retrieval system.
-- Run this script on your PostgreSQL database to create the required tables.

-- ============================================================================
-- Table: patients
-- Stores patient demographics and contact information
-- ============================================================================
CREATE TABLE IF NOT EXISTS patients (
    patient_id VARCHAR(50) PRIMARY KEY,
    patient_name VARCHAR(200) NOT NULL,
    age INTEGER,
    gender VARCHAR(20),
    weight_kg DECIMAL(5,2),
    height_cm DECIMAL(5,2),
    phone_number VARCHAR(20),
    preferred_language VARCHAR(10) DEFAULT 'en',
    notification_preferences JSONB DEFAULT '{}'::jsonb,
    date_of_birth DATE,
    blood_group VARCHAR(5),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes for faster queries
CREATE INDEX IF NOT EXISTS idx_patients_phone ON patients(phone_number);
CREATE INDEX IF NOT EXISTS idx_patients_name ON patients(patient_name);

-- ============================================================================
-- Table: patient_medical_history
-- Stores chronic conditions, allergies, surgeries, and family history
-- ============================================================================
CREATE TABLE IF NOT EXISTS patient_medical_history (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(50) REFERENCES patients(patient_id) ON DELETE CASCADE,
    chronic_conditions TEXT[],  -- Array of conditions
    allergies TEXT[],           -- Array of allergies
    past_surgeries TEXT[],      -- Array of surgeries with dates
    family_history TEXT[],      -- Array of family medical history
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index for patient lookup
CREATE INDEX IF NOT EXISTS idx_medical_history_patient ON patient_medical_history(patient_id);

-- ============================================================================
-- Table: patient_medications
-- Stores current and historical medications
-- ============================================================================
CREATE TABLE IF NOT EXISTS patient_medications (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(50) REFERENCES patients(patient_id) ON DELETE CASCADE,
    medicine_name VARCHAR(200) NOT NULL,
    strength VARCHAR(50),
    frequency VARCHAR(50),  -- e.g., "1-0-1", "twice daily"
    instructions TEXT,
    duration_days INTEGER,
    started_date DATE,
    stopped_date DATE,
    status VARCHAR(20) DEFAULT 'active',  -- active, stopped, completed
    prescribing_doctor VARCHAR(200),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_medications_patient ON patient_medications(patient_id);
CREATE INDEX IF NOT EXISTS idx_medications_status ON patient_medications(patient_id, status);
CREATE INDEX IF NOT EXISTS idx_medications_active ON patient_medications(patient_id) WHERE status = 'active';

-- ============================================================================
-- Table: lab_results
-- Stores laboratory test results
-- ============================================================================
CREATE TABLE IF NOT EXISTS lab_results (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(50) REFERENCES patients(patient_id) ON DELETE CASCADE,
    test_name VARCHAR(200) NOT NULL,
    value DECIMAL(10,2) NOT NULL,
    unit VARCHAR(50),
    reference_range VARCHAR(100),
    test_date DATE NOT NULL,
    is_abnormal BOOLEAN DEFAULT false,
    lab_name VARCHAR(200),
    ordering_doctor VARCHAR(200),
    notes TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Indexes
CREATE INDEX IF NOT EXISTS idx_lab_results_patient ON lab_results(patient_id);
CREATE INDEX IF NOT EXISTS idx_lab_results_date ON lab_results(patient_id, test_date DESC);
CREATE INDEX IF NOT EXISTS idx_lab_results_abnormal ON lab_results(patient_id, is_abnormal) WHERE is_abnormal = true;

-- ============================================================================
-- Table: prescriptions_history
-- Stores historical prescriptions (optional - for audit trail)
-- ============================================================================
CREATE TABLE IF NOT EXISTS prescriptions_history (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(50) REFERENCES patients(patient_id) ON DELETE CASCADE,
    prescription_date DATE NOT NULL,
    doctor_name VARCHAR(200),
    symptoms TEXT[],
    medicines JSONB,  -- Store medicines as JSON array
    notes TEXT,
    image_path VARCHAR(500),
    ocr_confidence DECIMAL(3,2),
    clinical_assessment JSONB,  -- Store assessment details
    final_message TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index
CREATE INDEX IF NOT EXISTS idx_prescriptions_patient ON prescriptions_history(patient_id);
CREATE INDEX IF NOT EXISTS idx_prescriptions_date ON prescriptions_history(patient_id, prescription_date DESC);

-- ============================================================================
-- Table: notification_log
-- Tracks sent notifications (optional - for monitoring)
-- ============================================================================
CREATE TABLE IF NOT EXISTS notification_log (
    id SERIAL PRIMARY KEY,
    patient_id VARCHAR(50) REFERENCES patients(patient_id) ON DELETE CASCADE,
    phone_number VARCHAR(20),
    notification_type VARCHAR(50),  -- critical_alert, clinical_warning, medication_schedule
    message TEXT,
    status VARCHAR(20),  -- sent, failed, disabled
    message_sid VARCHAR(100),
    error TEXT,
    language VARCHAR(10),
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

-- Index
CREATE INDEX IF NOT EXISTS idx_notification_log_patient ON notification_log(patient_id);
CREATE INDEX IF NOT EXISTS idx_notification_log_status ON notification_log(status, created_at DESC);

-- ============================================================================
-- Trigger: Update updated_at timestamp automatically
-- ============================================================================
CREATE OR REPLACE FUNCTION update_updated_at_column()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = CURRENT_TIMESTAMP;
    RETURN NEW;
END;
$$ language 'plpgsql';

-- Apply trigger to tables with updated_at
CREATE TRIGGER update_patients_updated_at BEFORE UPDATE ON patients
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_medical_history_updated_at BEFORE UPDATE ON patient_medical_history
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

CREATE TRIGGER update_medications_updated_at BEFORE UPDATE ON patient_medications
    FOR EACH ROW EXECUTE FUNCTION update_updated_at_column();

-- ============================================================================
-- Sample Data (for testing)
-- ============================================================================

-- Insert sample patient
INSERT INTO patients (patient_id, patient_name, age, gender, weight_kg, height_cm, phone_number, preferred_language)
VALUES 
    ('PT-77291', 'Rajesh Kumar', 55, 'Male', 75.0, 170.0, '+919876543210', 'en'),
    ('PT-12345', 'Priya Sharma', 42, 'Female', 65.0, 160.0, '+919876543211', 'hi')
ON CONFLICT (patient_id) DO NOTHING;

-- Insert medical history
INSERT INTO patient_medical_history (patient_id, chronic_conditions, allergies, past_surgeries, family_history)
VALUES 
    ('PT-77291', 
     ARRAY['Type 2 Diabetes Mellitus (T2DM)', 'Hypertension (HTN)'], 
     ARRAY['Penicillin'],
     ARRAY['Appendectomy (2010)'],
     ARRAY['Father: CAD', 'Mother: T2DM']),
    ('PT-12345',
     ARRAY['Asthma', 'GERD'],
     ARRAY['Sulfa drugs'],
     ARRAY['C-Section (2015)'],
     ARRAY['Mother: Hypertension'])
ON CONFLICT DO NOTHING;

-- Insert current medications
INSERT INTO patient_medications (patient_id, medicine_name, strength, frequency, instructions, duration_days, started_date, status)
VALUES 
    ('PT-77291', 'Metformin', '500mg', '1-0-1', 'Take with meals', 30, '2024-01-01', 'active'),
    ('PT-77291', 'Amlodipine', '5mg', '1-0-0', 'Take in morning', 30, '2024-01-01', 'active'),
    ('PT-12345', 'Salbutamol Inhaler', '100mcg', 'as needed', 'Use when needed for breathing difficulty', 90, '2024-01-01', 'active')
ON CONFLICT DO NOTHING;

-- Insert lab results
INSERT INTO lab_results (patient_id, test_name, value, unit, reference_range, test_date, is_abnormal)
VALUES 
    ('PT-77291', 'Serum Creatinine', 1.2, 'mg/dL', '0.7-1.3', '2024-01-15', false),
    ('PT-77291', 'HbA1c', 7.8, '%', '<5.7', '2024-01-15', true),
    ('PT-77291', 'Fasting Blood Sugar', 145, 'mg/dL', '70-100', '2024-01-15', true),
    ('PT-12345', 'Hemoglobin', 12.5, 'g/dL', '12-16', '2024-01-10', false)
ON CONFLICT DO NOTHING;

-- ============================================================================
-- Views (for easier data access)
-- ============================================================================

-- View: Complete patient summary
CREATE OR REPLACE VIEW patient_summary AS
SELECT 
    p.patient_id,
    p.patient_name,
    p.age,
    p.gender,
    p.weight_kg,
    p.height_cm,
    p.phone_number,
    p.preferred_language,
    h.chronic_conditions,
    h.allergies,
    COUNT(DISTINCT m.id) as active_medications_count,
    COUNT(DISTINCT l.id) as lab_results_count,
    MAX(l.test_date) as last_lab_date
FROM patients p
LEFT JOIN patient_medical_history h ON p.patient_id = h.patient_id
LEFT JOIN patient_medications m ON p.patient_id = m.patient_id AND m.status = 'active'
LEFT JOIN lab_results l ON p.patient_id = l.patient_id
GROUP BY p.patient_id, p.patient_name, p.age, p.gender, p.weight_kg, p.height_cm, 
         p.phone_number, p.preferred_language, h.chronic_conditions, h.allergies;

-- View: Active medications summary
CREATE OR REPLACE VIEW active_medications_summary AS
SELECT 
    patient_id,
    medicine_name,
    strength,
    frequency,
    instructions,
    started_date,
    CURRENT_DATE - started_date as days_on_medication
FROM patient_medications
WHERE status = 'active'
ORDER BY patient_id, started_date DESC;

-- View: Recent lab results (last 30 days)
CREATE OR REPLACE VIEW recent_lab_results AS
SELECT 
    patient_id,
    test_name,
    value,
    unit,
    reference_range,
    test_date,
    is_abnormal
FROM lab_results
WHERE test_date >= CURRENT_DATE - INTERVAL '30 days'
ORDER BY patient_id, test_date DESC;

-- ============================================================================
-- Functions (helper utilities)
-- ============================================================================

-- Function: Calculate BMI
CREATE OR REPLACE FUNCTION calculate_bmi(weight_kg DECIMAL, height_cm DECIMAL)
RETURNS DECIMAL AS $$
BEGIN
    IF height_cm IS NULL OR height_cm = 0 OR weight_kg IS NULL THEN
        RETURN NULL;
    END IF;
    RETURN ROUND((weight_kg / POWER(height_cm/100.0, 2))::DECIMAL, 1);
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- Function: Get patient age from DOB
CREATE OR REPLACE FUNCTION calculate_age(dob DATE)
RETURNS INTEGER AS $$
BEGIN
    IF dob IS NULL THEN
        RETURN NULL;
    END IF;
    RETURN EXTRACT(YEAR FROM AGE(dob));
END;
$$ LANGUAGE plpgsql IMMUTABLE;

-- ============================================================================
-- Grants (adjust as needed for your security requirements)
-- ============================================================================

-- Grant permissions to application user (replace 'app_user' with your username)
-- GRANT SELECT, INSERT, UPDATE ON ALL TABLES IN SCHEMA public TO app_user;
-- GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA public TO app_user;

-- ============================================================================
-- Notes:
-- ============================================================================
-- 1. Update the database connection details in config.py
-- 2. Ensure pgvector extension is installed for RAG functionality
-- 3. Run: CREATE EXTENSION IF NOT EXISTS vector;
-- 4. Adjust table permissions based on your security requirements
-- 5. Consider adding encryption for sensitive patient data (phone numbers, etc.)
-- 6. Implement proper backup and disaster recovery procedures
-- 7. Add audit logging for HIPAA compliance if required
-- ============================================================================

COMMIT;
