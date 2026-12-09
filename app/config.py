"""Runtime configuration, read from environment variables (and a local .env file)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

POLICIES_DIR = Path(os.getenv("POLICIES_DIR", ROOT / "policies"))

# LLM (Groq, OpenAI-compatible API)
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_BASE_URL = os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "20"))  # per attempt
# Total time budget for one /ask, including retries; the contract allows 60 s.
REQUEST_DEADLINE_S = float(os.getenv("REQUEST_DEADLINE_S", "50"))

# Retrieval
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
TOP_K = int(os.getenv("TOP_K", "6"))

PORT = int(os.getenv("PORT", "8000"))

REFUSAL_ANSWER = "The policy documents do not contain information about this."
