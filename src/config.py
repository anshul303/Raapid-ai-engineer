import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = BASE_DIR / "data" / "corpus"
EVAL_SET_PATH = BASE_DIR / "data" / "eval" / "eval_set.json"
EVAL_RESULTS_PATH = BASE_DIR / "data" / "eval" / "eval_results.json"

# Generation backend: "auto" (default), "ollama" (local, no key), or
# "openai" (hosted). "auto" resolves to openai when OPENAI_API_KEY is set,
# else falls back to local ollama -- see resolve_provider().
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "auto").strip().lower()

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
OPENAI_MODEL = os.environ.get("OPENAI_MODEL", "gpt-6-luna")

OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "gemma4:12b-mlx")

# Chunking: character-based sliding window (see ARCHITECTURE.md for reasoning).
CHUNK_SIZE_CHARS = int(os.environ.get("CHUNK_SIZE_CHARS", "600"))
CHUNK_OVERLAP_CHARS = int(os.environ.get("CHUNK_OVERLAP_CHARS", "120"))

# Retrieval
TOP_K = int(os.environ.get("TOP_K", "6"))
# Diversity cap: no single document may take more than this many of the TOP_K
# slots, so policy+patient questions see both sources.
MAX_CHUNKS_PER_DOCUMENT = int(os.environ.get("MAX_CHUNKS_PER_DOCUMENT", "3"))
MIN_SIMILARITY_THRESHOLD = float(os.environ.get("MIN_SIMILARITY_THRESHOLD", "0.12"))
# An "answered" response that also reports missing_information is a partial
# answer; its confidence can't exceed this (see guardrails.blended_confidence).
PARTIAL_ANSWER_CONFIDENCE_CAP = float(os.environ.get("PARTIAL_ANSWER_CONFIDENCE_CAP", "0.6"))

# LLM agent loop
MAX_TOOL_TURNS = int(os.environ.get("MAX_TOOL_TURNS", "6"))
MAX_REPAIR_ATTEMPTS = int(os.environ.get("MAX_REPAIR_ATTEMPTS", "2"))
LLM_MAX_RETRIES = int(os.environ.get("LLM_MAX_RETRIES", "3"))
LLM_TIMEOUT_SECONDS = float(os.environ.get("LLM_TIMEOUT_SECONDS", "30"))
LLM_MAX_OUTPUT_TOKENS = int(os.environ.get("LLM_MAX_OUTPUT_TOKENS", "1024"))


def resolve_provider() -> str:
    """Resolve LLM_PROVIDER to a concrete backend ("openai" or "ollama").

    "auto" prefers the hosted OpenAI backend when an API key is available
    (better accuracy), otherwise falls back to local Ollama (no key needed), so
    the service "just works" for a reviewer regardless of what they have set up.
    An explicit "openai"/"ollama" value is honored as-is.
    """
    provider = LLM_PROVIDER
    if provider == "auto":
        return "openai" if OPENAI_API_KEY else "ollama"
    return provider


def active_model() -> str:
    return OLLAMA_MODEL if resolve_provider() == "ollama" else OPENAI_MODEL
