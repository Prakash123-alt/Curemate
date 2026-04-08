import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

class Config:
    # Google AI Settings
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
    GOOGLE_CLOUD_PROJECT = os.getenv("GOOGLE_CLOUD_PROJECT")
    DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY")
    SERPER_API_KEY = os.getenv("SERPER_API_KEY")
    
    # Sarvam AI Translation
    SARVAM_API_KEY = os.getenv("SARVAM_API_KEY")
    
    # Database Configuration (PostgreSQL)
    PG_URI = os.getenv("PG_URI", "postgresql://postgres:mysecretpassword@localhost:5432/postgres")
    
    # Database Configuration (Neo4j Graph Database)
    NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
    NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
    NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")
    
    # Twilio Settings
    TWILIO_ACCOUNT_SID = os.getenv("TWILIO_ACCOUNT_SID")
    TWILIO_AUTH_TOKEN = os.getenv("TWILIO_AUTH_TOKEN")
    TWILIO_PHONE_NUMBER = os.getenv("TWILIO_PHONE_NUMBER", "+14155238886")
    
    # Ngrok Settings
    NGROK_AUTHTOKEN = os.getenv("NGROK_AUTHTOKEN")
    
    # LangSmith Tracing Settings
    LANGSMITH_API_KEY = os.getenv("LANGSMITH_API_KEY")
    LANGSMITH_TRACING = os.environ.get("LANGCHAIN_TRACING_V2", "false").lower() == "true"
    LANGSMITH_PROJECT = os.getenv("LANGSMITH_PROJECT", "sister-nani-medical-agent")
    
    # Google Project Settings
    GOOGLE_PROJECT = os.getenv("GOOGLE_PROJECT", "fluted-gantry-481004-f7")
    GOOGLE_LOCATION = os.getenv("GOOGLE_LOCATION", "us-central1")
    
    # Reliability Settings
    LLM_MAX_RETRIES = int(os.getenv("LLM_MAX_RETRIES", 3))
    LLM_RETRY_MIN_WAIT = int(os.getenv("LLM_RETRY_MIN_WAIT", 1)) # seconds
    LLM_RETRY_MAX_WAIT = int(os.getenv("LLM_RETRY_MAX_WAIT", 10)) # seconds

    # RAT Engine Settings (Retrieval-Augmented Thinking for L3 reasoning)
    RAT_MAX_ITERATIONS = int(os.getenv("RAT_MAX_ITERATIONS", 3))
    RAT_CONFIDENCE_THRESHOLD = float(os.getenv("RAT_CONFIDENCE_THRESHOLD", 0.80))
    RAT_THINK_TIMEOUT = float(os.getenv("RAT_THINK_TIMEOUT", 45.0))
    RAT_ASSESS_TIMEOUT = float(os.getenv("RAT_ASSESS_TIMEOUT", 60.0))
    RAT_RETRIEVE_TIMEOUT = float(os.getenv("RAT_RETRIEVE_TIMEOUT", 10.0))
    
    # Context Management Settings
    MAX_HISTORY_LENGTH = int(os.getenv("MAX_HISTORY_LENGTH", 15))

    # Vitals Alert Thresholds (for vitals_parser_node)
    VITALS_HIGH_BP_SYSTOLIC  = int(os.getenv("VITALS_HIGH_BP_SYSTOLIC",  160))   # mmHg
    VITALS_LOW_SPO2          = int(os.getenv("VITALS_LOW_SPO2",           92))    # %
    VITALS_HIGH_PULSE        = int(os.getenv("VITALS_HIGH_PULSE",         110))   # bpm
    VITALS_HIGH_TEMP_F       = float(os.getenv("VITALS_HIGH_TEMP_F",      100.4)) # °F
    VITALS_HIGH_GLUCOSE      = int(os.getenv("VITALS_HIGH_GLUCOSE",       300))   # mg/dL (random)

    # Lab Critical Thresholds (for lab_interpreter_node)
    LAB_CREATININE_DANGER    = float(os.getenv("LAB_CREATININE_DANGER",   2.0))   # mg/dL
    LAB_POTASSIUM_HIGH       = float(os.getenv("LAB_POTASSIUM_HIGH",      5.5))   # mEq/L
    LAB_POTASSIUM_LOW        = float(os.getenv("LAB_POTASSIUM_LOW",       3.0))   # mEq/L
    LAB_SODIUM_LOW           = float(os.getenv("LAB_SODIUM_LOW",          125))   # mEq/L
    LAB_HBA1C_POOR           = float(os.getenv("LAB_HBA1C_POOR",          9.0))   # %
    LAB_WBC_HIGH             = float(os.getenv("LAB_WBC_HIGH",            11.0))  # ×10³/µL
    LAB_HEMOGLOBIN_LOW       = float(os.getenv("LAB_HEMOGLOBIN_LOW",      8.0))   # g/dL

    # Memory Write-Back Settings
    MEMORY_MIN_MESSAGES      = int(os.getenv("MEMORY_MIN_MESSAGES",       2))     # minimum chat turns before writing
    MEMORY_MAX_FACTS_PER_RUN = int(os.getenv("MEMORY_MAX_FACTS_PER_RUN", 3))     # max facts to extract+store per run
    
    # Server Settings
    PORT = int(os.getenv("PORT", 8000))
    
    # Application Paths
    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
    
    # Ensure upload directory exists
    if not os.path.exists(UPLOAD_DIR):
        os.makedirs(UPLOAD_DIR)

# Global config instance
config = Config()
