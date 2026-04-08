# Database Setup Guide for Medical AI Agent

## Overview

This guide covers setting up the PostgreSQL database for production deployment of the Medical AI Agent system. The database stores patient demographics, medical history, medications, and lab results.

---

## Prerequisites

- PostgreSQL 13+ with Cloud SQL or local installation
- `psql` command-line tool
- Database credentials (host, user, password)
- `pgvector` extension installed (for RAG functionality)

---

## Quick Setup

### 1. Connect to Your PostgreSQL Database

```bash
# GCP Cloud SQL (via Cloud SQL Proxy)
./cloud_sql_proxy -instances=fluted-gantry-481004-f7:us-central1:curemate-db=tcp:5432

# Then connect
psql -h localhost -U postgres -d postgres

# Or direct connection if public IP is configured
psql "host=YOUR_HOST user=postgres dbname=postgres password=YOUR_PASSWORD"
```

### 2. Run the Schema Script

```bash
# From the medical_ai_agent directory
psql -h localhost -U postgres -d postgres -f database_schema.sql

# Or copy-paste the SQL directly into psql
\i database_schema.sql
```

### 3. Verify Tables Created

```sql
-- List all tables
\dt

-- You should see:
-- patients
-- patient_medical_history
-- patient_medications
-- lab_results
-- prescriptions_history
-- notification_log

-- Check sample data
SELECT * FROM patients;
SELECT * FROM patient_summary;
```

---

## Database Schema

### Core Tables

#### 1. **patients** - Patient Demographics
```sql
patient_id (PK)     -- Unique identifier (e.g., "PT-77291")
patient_name        -- Full name
age                 -- Age in years
gender              -- Male/Female/Other
weight_kg           -- Weight in kilograms
height_cm           -- Height in centimeters
phone_number        -- WhatsApp number (+919876543210)
preferred_language  -- en/hi/other
notification_preferences  -- JSON settings
```

#### 2. **patient_medical_history** - Medical History
```sql
patient_id (FK)      -- Links to patients
chronic_conditions   -- Array: ["T2DM", "HTN"]
allergies           -- Array: ["Penicillin"]
past_surgeries      -- Array: ["Appendectomy (2010)"]
family_history      -- Array: ["Father: CAD"]
```

#### 3. **patient_medications** - Current & Historical Medications
```sql
patient_id (FK)     -- Links to patients
medicine_name       -- "Metformin"
strength            -- "500mg"
frequency           -- "1-0-1" or "twice daily"
instructions        -- "Take with meals"
duration_days       -- 30
started_date        -- Date started
status              -- active/stopped/completed
```

#### 4. **lab_results** - Laboratory Test Results
```sql
patient_id (FK)     -- Links to patients
test_name           -- "Serum Creatinine"
value               -- 1.2
unit                -- "mg/dL"
reference_range     -- "0.7-1.3"
test_date           -- Date of test
is_abnormal         -- true/false
```

### Supporting Tables

- **prescriptions_history** - Audit trail of prescriptions
- **notification_log** - WhatsApp notification tracking

---

## Sample Queries

### Get Complete Patient Data
```sql
SELECT 
    p.*,
    h.chronic_conditions,
    h.allergies,
    h.past_surgeries,
    h.family_history
FROM patients p
LEFT JOIN patient_medical_history h ON p.patient_id = h.patient_id
WHERE p.patient_id = 'PT-77291';
```

### Get Active Medications
```sql
SELECT 
    medicine_name,
    strength,
    frequency,
    instructions,
    started_date
FROM patient_medications
WHERE patient_id = 'PT-77291' 
    AND status = 'active'
ORDER BY started_date DESC;
```

### Get Recent Lab Results (Last 30 Days)
```sql
SELECT 
    test_name,
    value,
    unit,
    reference_range,
    test_date,
    is_abnormal
FROM lab_results
WHERE patient_id = 'PT-77291'
    AND test_date >= CURRENT_DATE - INTERVAL '30 days'
ORDER BY test_date DESC;
```

### Calculate BMI for All Patients
```sql
SELECT 
    patient_id,
    patient_name,
    weight_kg,
    height_cm,
    calculate_bmi(weight_kg, height_cm) as bmi,
    CASE 
        WHEN calculate_bmi(weight_kg, height_cm) < 18.5 THEN 'Underweight'
        WHEN calculate_bmi(weight_kg, height_cm) BETWEEN 18.5 AND 24.9 THEN 'Normal'
        WHEN calculate_bmi(weight_kg, height_cm) BETWEEN 25 AND 29.9 THEN 'Overweight'
        ELSE 'Obese'
    END as bmi_category
FROM patients
WHERE weight_kg IS NOT NULL AND height_cm IS NOT NULL;
```

---

## Data Migration

### Import Patient Data from CSV

```sql
-- Create temporary table
CREATE TEMP TABLE temp_patients (
    patient_id VARCHAR(50),
    patient_name VARCHAR(200),
    age INTEGER,
    gender VARCHAR(20),
    weight_kg DECIMAL(5,2),
    height_cm DECIMAL(5,2),
    phone_number VARCHAR(20),
    preferred_language VARCHAR(10)
);

-- Copy from CSV
\copy temp_patients FROM 'patients.csv' WITH CSV HEADER;

-- Insert into main table
INSERT INTO patients 
SELECT * FROM temp_patients
ON CONFLICT (patient_id) DO UPDATE 
SET patient_name = EXCLUDED.patient_name,
    age = EXCLUDED.age,
    updated_at = CURRENT_TIMESTAMP;
```

---

## Configuration

### Update config.py

```python
# medical_ai_agent/config.py

# Database Configuration
PROJECT_ID = "fluted-gantry-481004-f7"
REGION = "us-central1"
INSTANCE = "curemate-db"
DB_NAME = "postgres"
DB_USER = "postgres"
DB_PASSWORD = os.getenv("CUREMATE_DB_PASSWORD", "YOUR_PASSWORD")
```

### Set Environment Variable

```bash
# Linux/Mac
export CUREMATE_DB_PASSWORD="your_secure_password"

# Windows PowerShell
$env:CUREMATE_DB_PASSWORD="your_secure_password"

# Or add to .env file
echo "CUREMATE_DB_PASSWORD=your_secure_password" >> .env
```

---

## Testing Patient Data Retrieval

### Python Test Script

```python
import asyncio
from medical_ai_agent.patient_data_retriever import get_patient_data

async def test_retrieval():
    # Try to fetch patient
    patient = await get_patient_data("PT-77291")
    
    if patient:
        print(f"✓ Patient: {patient.patient_name}")
        print(f"  Age: {patient.age}, Gender: {patient.gender}")
        print(f"  BMI: {patient.BMI:.1f}")
        print(f"  CrCl: {patient.creatinine_clearance:.1f} mL/min")
        print(f"  Medications: {len(patient.current_medications)}")
        print(f"  Lab Results: {len(patient.latest_lab_results)}")
    else:
        print("✗ Patient not found or database unavailable")

if __name__ == "__main__":
    asyncio.run(test_retrieval())
```

Save as `test_patient_retrieval.py` and run:
```bash
python test_patient_retrieval.py
```

---

## Maintenance

### Update Patient Data
```sql
-- Update patient demographics
UPDATE patients 
SET weight_kg = 77.5, 
    updated_at = CURRENT_TIMESTAMP
WHERE patient_id = 'PT-77291';

-- Add new medication
INSERT INTO patient_medications (
    patient_id, medicine_name, strength, frequency, 
    instructions, duration_days, started_date, status
)
VALUES (
    'PT-77291', 'Atorvastatin', '10mg', '0-0-1',
    'Take at bedtime', 30, CURRENT_DATE, 'active'
);

-- Add new lab result
INSERT INTO lab_results (
    patient_id, test_name, value, unit, 
    reference_range, test_date, is_abnormal
)
VALUES (
    'PT-77291', 'LDL Cholesterol', 145, 'mg/dL',
    '<100', CURRENT_DATE, true
);
```

### Stop Medication
```sql
UPDATE patient_medications
SET status = 'stopped',
    stopped_date = CURRENT_DATE,
    notes = 'Switched to alternative'
WHERE patient_id = 'PT-77291' 
    AND medicine_name = 'Metformin';
```

### Clean Old Data
```sql
-- Archive old prescriptions (older than 1 year)
DELETE FROM prescriptions_history
WHERE created_at < CURRENT_DATE - INTERVAL '1 year';

-- Archive old notifications (older than 90 days)
DELETE FROM notification_log
WHERE created_at < CURRENT_DATE - INTERVAL '90 days';
```

---

## Security Best Practices

### 1. Encryption
- Enable SSL/TLS for database connections
- Encrypt sensitive fields (phone numbers, names)
- Use PostgreSQL's `pgcrypto` extension

### 2. Access Control
```sql
-- Create application user with limited permissions
CREATE USER medai_app WITH PASSWORD 'secure_password';

-- Grant only necessary permissions
GRANT SELECT, INSERT, UPDATE ON patients TO medai_app;
GRANT SELECT, INSERT, UPDATE ON patient_medications TO medai_app;
GRANT SELECT, INSERT, UPDATE ON lab_results TO medai_app;
GRANT SELECT ON patient_medical_history TO medai_app;

-- Revoke dangerous permissions
REVOKE DELETE ON ALL TABLES IN SCHEMA public FROM medai_app;
```

### 3. Audit Logging
```sql
-- Enable query logging
ALTER DATABASE postgres SET log_statement = 'mod';

-- Track who modified data
ALTER TABLE patients ADD COLUMN modified_by VARCHAR(100);
ALTER TABLE patient_medications ADD COLUMN modified_by VARCHAR(100);
```

### 4. Backup Strategy
```bash
# Daily backup
pg_dump -h localhost -U postgres -d postgres > backup_$(date +%Y%m%d).sql

# Automated backup (add to cron)
0 2 * * * pg_dump -h localhost -U postgres postgres | gzip > /backups/medai_$(date +\%Y\%m\%d).sql.gz
```

---

## Troubleshooting

### Connection Issues
```bash
# Test connection
psql -h YOUR_HOST -U postgres -d postgres -c "SELECT version();"

# Check if Cloud SQL Proxy is running
ps aux | grep cloud_sql_proxy

# Test from Python
python -c "import asyncio; from langchain_google_cloud_sql_pg import PostgresEngine; print('OK')"
```

### Performance Issues
```sql
-- Check table sizes
SELECT 
    tablename,
    pg_size_pretty(pg_total_relation_size(schemaname||'.'||tablename)) AS size
FROM pg_tables
WHERE schemaname = 'public'
ORDER BY pg_total_relation_size(schemaname||'.'||tablename) DESC;

-- Analyze slow queries
EXPLAIN ANALYZE 
SELECT * FROM patients WHERE patient_id = 'PT-77291';

-- Rebuild indexes
REINDEX TABLE patients;
```

### Missing Extensions
```sql
-- Install pgvector (if not already installed)
CREATE EXTENSION IF NOT EXISTS vector;

-- Verify extensions
SELECT * FROM pg_extension;
```

---

## Production Checklist

- [ ] Database schema applied
- [ ] Sample data loaded and verified
- [ ] Indexes created for performance
- [ ] Views and functions working
- [ ] Application user created with proper permissions
- [ ] SSL/TLS enabled for connections
- [ ] Backup strategy configured
- [ ] Monitoring and alerting set up
- [ ] Connection pooling configured (PgBouncer)
- [ ] Database credentials stored securely (environment variables)
- [ ] Audit logging enabled
- [ ] Performance tuning completed
- [ ] Disaster recovery plan documented

---

## Next Steps

1. **Populate Patient Data:** Import existing patient records
2. **Test Retrieval:** Run test script to verify data access
3. **Monitor Performance:** Check query execution times
4. **Set Up Backups:** Configure automated backup schedule
5. **Configure Monitoring:** Set up database monitoring (Cloud Monitoring, pgAdmin)

---

## Support

For issues:
- Check logs: `tail -f /var/log/postgresql/postgresql-*.log`
- Review patient_data_retriever.py for connection logic
- Verify config.py has correct database credentials
- Test connection with psql directly

---

**Database setup complete!** The Medical AI Agent can now retrieve real patient data from PostgreSQL.
