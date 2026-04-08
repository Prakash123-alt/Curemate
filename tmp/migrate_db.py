import psycopg2
import os

PG_URI = os.getenv("PG_URI", "postgresql://postgres:mysecretpassword@localhost:5432/postgres")

def migrate():
    try:
        conn = psycopg2.connect(PG_URI)
        cursor = conn.cursor()
        print("Connecting to database...")
        
        # Add is_verified column if it doesn't exist
        cursor.execute("""
            ALTER TABLE prescriptions 
            ADD COLUMN IF NOT EXISTS is_verified BOOLEAN DEFAULT FALSE;
        """)
        
        conn.commit()
        print("Successfully added 'is_verified' column to 'prescriptions' table.")
        conn.close()
    except Exception as e:
        print(f"Migration failed: {e}")

if __name__ == "__main__":
    migrate()
