# src/classifier/gemini/config.py
"""Configuration for the Gemini-based classifier.

This is a NEW, standalone config that does not touch the existing
`classifier.config.LLM_CONFIG` (Ollama/OpenAI). Settings are read from a `.env`
file in the project root (or from real environment variables), so the API key
never gets committed to source control.

Create a `.env` file next to `pyproject.toml`:

    GEMINI_API_KEY=your-key-here
    GEMINI_MODEL=gemini-flash-latest   # optional

Get a key from https://aistudio.google.com/app/apikey
"""
import os

from dotenv import load_dotenv

# Load variables from a .env file if present. Real environment variables always
# win over .env values (override=False), which is the safe default.
load_dotenv(override=False)

GEMINI_CONFIG: dict[str, str] = {
    # API key is read from the environment / .env. GOOGLE_API_KEY is the SDK's
    # default env var; GEMINI_API_KEY is also accepted for convenience.
    "api_key": os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY", ""),
    # Any current Gemini model id. "gemini-flash-latest" tracks the current
    # recommended flash model; alternatives: "gemini-3.5-flash", "gemini-2.5-pro".
    "model": os.environ.get("GEMINI_MODEL", "gemini-flash-latest"),
}

# Retry behaviour for transient errors (503 model overload, 429 rate limit).
# The client retries with exponential backoff: delay = base * 2**attempt,
# capped at max_backoff. Set GEMINI_MAX_RETRIES=0 to disable retries.
GEMINI_RETRY = {
    "max_retries": int(os.environ.get("GEMINI_MAX_RETRIES", "4")),
    "base_seconds": float(os.environ.get("GEMINI_RETRY_BASE_SECONDS", "2")),
    "max_backoff_seconds": float(os.environ.get("GEMINI_RETRY_MAX_SECONDS", "30")),
}


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Prompt-caching behaviour.
#
# Gemini 2.5+ models apply *implicit* caching automatically: because the static
# classification rules are sent first as a `system_instruction`, repeated calls
# reuse that prefix at a discount with no extra code. This is always on.
#
# *Explicit* caching (opt-in) creates a named CachedContent for the system
# instruction and reuses it across calls for a fixed TTL. It guarantees the
# discount and is worth enabling for high-volume batch runs, but the instruction
# must exceed the model's minimum cacheable token count (≈1024 for Flash) or the
# create call is rejected — in which case the client silently falls back to the
# implicit path. Enable with GEMINI_USE_EXPLICIT_CACHE=true.
GEMINI_CACHE = {
    "use_explicit_cache": _as_bool(os.environ.get("GEMINI_USE_EXPLICIT_CACHE", "false")),
    "ttl_seconds": int(os.environ.get("GEMINI_CACHE_TTL_SECONDS", "3600")),
}

# Concurrency (fan-out).
#
# For large packages the batch is split into groups of `chunk_size` files, each
# sent as its own request (with the same system instruction + full TOC, so
# classification quality is unchanged) and dispatched concurrently, then merged.
#
# Because LLM latency is dominated by *output* token generation (produced
# sequentially), a smaller chunk means less output per call and more calls
# overlapping — so wall-clock scales roughly with chunk_size, not file count.
# The default of 10 keeps a 50+ file book under the latency of one ~10-file
# call. Set GEMINI_CHUNK_SIZE=0 to disable chunking (always one call); small
# books that fit in a single chunk still make just one call.
#
# `max_concurrency` bounds how many chunk requests are in flight at once so a
# very large book doesn't fire dozens of simultaneous calls and trip 429 rate
# limits (which would then serialize behind retry backoff, defeating the
# fan-out). Set GEMINI_MAX_CONCURRENCY=0 for unbounded.
GEMINI_CONCURRENCY = {
    "chunk_size": int(os.environ.get("GEMINI_CHUNK_SIZE", "10")),
    "max_concurrency": int(os.environ.get("GEMINI_MAX_CONCURRENCY", "8")),
}
