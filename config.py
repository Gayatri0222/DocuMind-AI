
"""All settings in one place."""
import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# OpenRouter AI
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "").strip()
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "openrouter/free")
OPENROUTER_TIMEOUT = int(os.getenv("OPENROUTER_TIMEOUT", "180"))

# Backward-compatible names used by existing backend/frontend
OLLAMA_API_KEY = OPENROUTER_API_KEY
OLLAMA_BASE_URL = OPENROUTER_BASE_URL
OLLAMA_MODEL = OPENROUTER_MODEL
OLLAMA_NUM_CTX = 8192
OLLAMA_TIMEOUT = OPENROUTER_TIMEOUT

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
