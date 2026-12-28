
"""All settings in one place."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Optional online AI (Groq free plan, no card). Leave the key empty to use the built-in engine.
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
GROQ_TIMEOUT = int(os.getenv("GROQ_TIMEOUT", "60"))

# Embeddings and retrieval
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "700"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "5"))
SIMILARITY_THRESHOLD = float(os.getenv("SIMILARITY_THRESHOLD", "0.25"))

# Summaries
SECTION_CHARS = int(os.getenv("SECTION_CHARS", "6000"))

# Uploads and storage
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))
DATA_DIR = Path(os.getenv("DATA_DIR") or BASE_DIR / "data")

# Backend URL
API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
