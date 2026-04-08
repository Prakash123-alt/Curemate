import psycopg2
import os
import re

# Manual .env loading
def load_env(path=".env"):
    if os.path.exists(path):
        with open(path, "r") as f:
            for line in f:
                if "=" in line and not line.startswith("#"):
                    key, value = line.strip().split("=", 1)
                    os.environ[key] = value

load_env("d:\\project\\AI Agent\\.env")
PG_URI = os.getenv("PG_URI")

def migrate():
    if not PG_URI:
        print("PG_URI not found in environment or .env file.")
        return

    try:
        print(f"Connecting to database at {PG_URI.split('@')[-1]}...")
        conn = psycopg2.connect(PG_URI)
        cursor = conn.cursor()
        
        # Add is_verified column if it doesn't exist
        print("Adding 'is_verified' column...")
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
