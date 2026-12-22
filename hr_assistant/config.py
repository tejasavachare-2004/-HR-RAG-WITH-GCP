"""01 · config - application settings read only from .env.

Defaults are local-first. No Google Cloud credentials or cloud storage
configuration are required.
"""

import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))

## GEMINI

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
GEMINI_REQUEST_TIMEOUT_SECONDS = int(os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS", "60"))

## LLM PROVIDER

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama").strip().lower()
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
OLLAMA_MODEL_SETTING = os.getenv("OLLAMA_MODEL", "").strip()
OLLAMA_MODEL = (
    "llama3.1:8b"
    if not OLLAMA_MODEL_SETTING or "qwen" in OLLAMA_MODEL_SETTING.lower()
    else OLLAMA_MODEL_SETTING
)
OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "4096"))
OLLAMA_NUM_PREDICT = int(os.getenv("OLLAMA_NUM_PREDICT", "512"))
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "0"))
OLLAMA_REQUEST_TIMEOUT = int(os.getenv("OLLAMA_REQUEST_TIMEOUT", "120"))

## LOCAL STORAGE

STORAGE_DIR = os.getenv("STORAGE_DIR", os.path.join(BASE_DIR, "storage"))
DOCUMENTS_DIR = os.getenv("DOCUMENTS_DIR", os.path.join(STORAGE_DIR, "documents"))
PROCESSED_DIR = os.getenv("PROCESSED_DIR", os.path.join(STORAGE_DIR, "processed"))
EMBEDDINGS_DIR = os.getenv("EMBEDDINGS_DIR", os.path.join(STORAGE_DIR, "embeddings"))
METADATA_DIR = os.getenv("METADATA_DIR", os.path.join(STORAGE_DIR, "metadata"))
VECTOR_DB_DIR = os.getenv("VECTOR_DB_DIR", os.path.join(STORAGE_DIR, "vector_db"))

## MODELS

EMBEDDING_MODEL_NAME = OLLAMA_EMBEDDING_MODEL
RERANKER_MODEL_NAME = os.getenv(
    "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

## QDRANT

QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "hr_policies")
QDRANT_NOISY_COLLECTION_NAME = os.getenv(
    "QDRANT_NOISY_COLLECTION_NAME", "hr_policies_noisy_demo"
)

## CHUNK / TEXT SPLITTING CONFIG

CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "60"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "25"))

## RETRIEVAL RESULTS

# Broad questions ("list all maternity leave provisions") need enough
# chunks in context to answer in full; at CHUNK_SIZE=500 a single
# multi-section policy doc is often 4-5 chunks, so a small top_k can't
# return the whole thing no matter how the prompt is worded.
TOP_K_RESULTS = 5
RERANK_CANDIDATE_K = 12  # wider shortlist retrieved before re-ranking

## RELIABILITY — scope guardrail (see hr_assistant/tools.py)

# Exact values used in each policy file's "Policy Category:" line. The
# search tool hard-filters retrieval to only these categories — non-HR
# chunks (Finance/Sales/Operations/Business) are structurally unreachable,
# regardless of how confused embedding similarity gets.
HR_POLICY_CATEGORIES = {
    "Leave", "Work From Home", "Probation", "Notice Period", "Reimbursement",
    "Code of Conduct", "Holidays", "Maternity Paternity", "Travel Expense", "Exit Process",
}

# Post-rerank relevance score cutoff. Calibrated against the local
# ms-marco CrossEncoder: relevant PDF evidence can score around 0.27 after
# sigmoid normalization, while adjacent but non-answering chunks score lower.
RELEVANCE_THRESHOLD = 0.25

## RELIABILITY — local input/output safety guardrail

GUARDRAIL_PROVIDER = os.getenv("GUARDRAIL_PROVIDER", "local")

# What to do when the guardrail PROVIDER itself errors (an API failure, not
# a content block). Input fails closed — an unscreened prompt must never
# reach the model. Output fails open — a transient screening error
# shouldn't discard an answer the model already produced. Both overridable.
# See hr_assistant/guardrails.py.
GUARDRAIL_FAIL_OPEN_INPUT = os.getenv("GUARDRAIL_FAIL_OPEN_INPUT", "false").strip().lower() == "true"
GUARDRAIL_FAIL_OPEN_OUTPUT = os.getenv("GUARDRAIL_FAIL_OPEN_OUTPUT", "true").strip().lower() == "true"

# The input guardrail screens the current question plus up to this many of
# the most recent *user* turns for the thread (0 disables history
# screening) — so a multi-turn attack that looks harmless message-by-message
# is still caught in aggregate. Assistant answers and tool output are never
# included. See hr_assistant/thread_memory.py's input_text_for_screening.
GUARDRAIL_HISTORY_TURNS = int(os.getenv("GUARDRAIL_HISTORY_TURNS", "6"))

## RELIABILITY — semantic cache

SEMANTIC_CACHE_THRESHOLD = 0.93  # cosine similarity above this = cache hit

# Bound the in-memory cache: a long-lived process shouldn't grow forever,
# and a stale answer (policy changed + re-ingested) shouldn't be served
# indefinitely. Past MAX_ENTRIES the oldest entry is evicted; entries older
# than TTL_SECONDS are ignored on lookup (0 = never expire).
SEMANTIC_CACHE_MAX_ENTRIES = int(os.getenv("SEMANTIC_CACHE_MAX_ENTRIES", "500"))
SEMANTIC_CACHE_TTL_SECONDS = int(os.getenv("SEMANTIC_CACHE_TTL_SECONDS", "3600"))

# System-prompt text: hr_assistant/prompts.py (02).


def check_api_keys() -> None:
    """Require the Gemini key only when answer generation is needed."""
    if not GEMINI_API_KEY:
        raise ValueError(
            "GEMINI_API_KEY is not configured. Copy .env.example to .env "
            "and set it to a valid Google AI Studio API key."
        )
