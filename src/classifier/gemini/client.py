# src/classifier/gemini/client.py
"""Gemini-backed classification client (async).

Async counterpart of `classifier.llm_client.classify_with_llm` that calls the
Google Gemini API (via the `google-genai` SDK's async surface, `client.aio`)
instead of Ollama/OpenAI. `classify_with_gemini` is a coroutine — await it from
an async endpoint so the network round-trip yields the event loop to other
requests.

The prompt building and JSON parsing are reused from `classifier.llm_client`
so the two backends behave identically — only the model call differs.

Requires the SDK:  uv add google-genai
And an API key in .env:  GEMINI_API_KEY=your-key-here
"""
import asyncio
import hashlib
import logging
import time

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from classifier.gemini.config import (
    GEMINI_CACHE,
    GEMINI_CONCURRENCY,
    GEMINI_CONFIG,
    GEMINI_RETRY,
)
from classifier.llm_client import (
    build_conflict_user_content,
    build_system_instruction,
    build_user_content,
    parse_llm_response,
)

logger = logging.getLogger(__name__)


class GeminiError(RuntimeError):
    """Raised when the Gemini classification call fails, carrying a clear message.

    The router converts this into an HTTP 502 with the message as `detail`, so
    the caller sees exactly what went wrong instead of a silent empty result.
    """


# ── Shared client (connection pooling) ───────────────────────────────────────
# A genai.Client owns an httpx pool (keep-alive sockets + TLS sessions). Building
# one per request throws that pool away every call; hoisting a single client and
# reusing it keeps connections warm and cuts per-call setup. The async surface
# (client.aio) is safe to share across concurrent coroutines. Rebuilt only if the
# configured API key changes; tests can force a rebuild by setting `_client=None`.
_client: "genai.Client | None" = None
_client_api_key: str | None = None


def _get_client(api_key: str) -> "genai.Client":
    """Return the process-wide Gemini client, building it once per API key."""
    global _client, _client_api_key
    if _client is None or _client_api_key != api_key:
        _client = genai.Client(api_key=api_key)
        _client_api_key = api_key
    return _client


# ── Explicit prompt cache ────────────────────────────────────────────────────
# Maps (model, sha256(system_instruction)) → {"name": <cache name>, "expires_at"}
# so repeated calls with the same static instruction reuse one server-side
# CachedContent instead of re-uploading it. Guarded by an asyncio lock so
# concurrent requests don't each create a duplicate cache.
_explicit_cache_lock = asyncio.Lock()
_explicit_cache_state: dict[tuple[str, str], dict] = {}


async def _get_or_create_explicit_cache(
    client: "genai.Client", model: str, system_instruction: str
) -> str | None:
    """Return a reusable CachedContent name for the instruction, or None.

    Returns None (so the caller falls back to an inline system_instruction) when
    explicit caching is disabled or the instruction is too small for the model
    to cache — creating the cache raises in that case and must not be fatal.
    """
    key = (model, hashlib.sha256(system_instruction.encode()).hexdigest())
    ttl = int(GEMINI_CACHE["ttl_seconds"])
    now = time.time()

    async with _explicit_cache_lock:
        entry = _explicit_cache_state.get(key)
        # Reuse only while comfortably inside the TTL (30s safety margin).
        if entry and entry["expires_at"] - 30 > now:
            return entry["name"]

        try:
            cache = await client.aio.caches.create(
                model=model,
                config=types.CreateCachedContentConfig(
                    system_instruction=system_instruction,
                    ttl=f"{ttl}s",
                ),
            )
        except Exception as exc:
            # Most commonly the instruction is below the model's minimum
            # cacheable token count. Log once and fall back to implicit caching.
            logger.info(
                "Explicit Gemini cache unavailable (%s: %s); using implicit "
                "prefix caching instead.",
                type(exc).__name__, exc,
            )
            return None

        _explicit_cache_state[key] = {"name": cache.name, "expires_at": now + ttl}
        logger.info("Created explicit Gemini cache %s (ttl=%ds)", cache.name, ttl)
        return cache.name


def _is_transient(exc: Exception) -> bool:
    """True for errors worth retrying: 5xx server errors and 429 rate limits."""
    if isinstance(exc, genai_errors.ServerError):
        # All 5xx, including 503 UNAVAILABLE (model overloaded).
        return True
    if isinstance(exc, genai_errors.ClientError):
        # 429 RESOURCE_EXHAUSTED — per-minute limits reset, so backoff can help.
        return getattr(exc, "code", None) == 429
    return False


async def _generate_with_retry(
    client: "genai.Client",
    user_content: str,
    system_instruction: str,
    cached_content: str | None,
) -> str:
    """Call Gemini, retrying transient errors with exponential backoff.

    When `cached_content` is set, the static instruction lives in that
    server-side cache; otherwise it is sent inline as `system_instruction`
    (which Gemini 2.5+ still caches implicitly). Either way the volatile
    per-request text is passed as `contents`.
    """
    max_retries = int(GEMINI_RETRY["max_retries"])
    base = float(GEMINI_RETRY["base_seconds"])
    cap = float(GEMINI_RETRY["max_backoff_seconds"])

    config_kwargs: dict = {
        "temperature": 0,
        # Ask Gemini to return raw JSON so parsing is robust.
        "response_mime_type": "application/json",
    }
    if cached_content:
        config_kwargs["cached_content"] = cached_content
    else:
        config_kwargs["system_instruction"] = system_instruction

    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):  # attempt 0 is the first try
        try:
            response = await client.aio.models.generate_content(
                model=GEMINI_CONFIG["model"],
                contents=user_content,
                config=types.GenerateContentConfig(**config_kwargs),
            )
            return response.text or ""
        except Exception as exc:
            last_exc = exc
            if attempt >= max_retries or not _is_transient(exc):
                raise
            delay = min(base * (2 ** attempt), cap)
            logger.warning(
                "Gemini transient error (%s), retrying in %.1fs (attempt %d/%d)",
                type(exc).__name__, delay, attempt + 1, max_retries,
            )
            # Async sleep so the backoff never blocks the event loop.
            await asyncio.sleep(delay)
    # Unreachable (loop either returns or raises), but keeps type-checkers happy.
    raise last_exc  # type: ignore[misc]


# ── Concurrency (fan-out) ────────────────────────────────────────────────────
# The default path is one batch call for the whole book. For large packages that
# request is split into `chunk_size`-file groups, each sent as its own request
# and run concurrently on the event loop, then merged. Every chunk carries the
# same system instruction + full TOC, so classification quality is unchanged;
# only the file list differs per chunk. The assembler re-orders the merged
# results afterwards, so chunk boundaries don't affect the final ordering.


def _chunk_files(
    file_heads: dict[str, str],
    file_serials: dict[str, str | None],
    chunk_size: int,
) -> list[tuple[dict[str, str], dict[str, str | None]]]:
    """Split the files into `chunk_size`-sized (heads, serials) groups.

    Returns a single group (the whole book) when chunking is disabled
    (`chunk_size <= 0`) or the book already fits in one chunk — that group takes
    the original single-call path with no fan-out overhead.
    """
    items = list(file_heads.items())
    if chunk_size <= 0 or len(items) <= chunk_size:
        return [(file_heads, file_serials)]

    chunks: list[tuple[dict[str, str], dict[str, str | None]]] = []
    for start in range(0, len(items), chunk_size):
        heads = dict(items[start : start + chunk_size])
        serials = {name: file_serials.get(name) for name in heads}
        chunks.append((heads, serials))
    return chunks


async def _classify_chunk(
    client: "genai.Client",
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    file_serials: dict[str, str | None],
    system_instruction: str,
    cached_content: str | None,
) -> list[dict]:
    """Classify one chunk of files. Raises `GeminiError` if it can't be parsed."""
    user_content = build_user_content(
        publisher_code, book_code, toc_text, file_heads, file_serials
    )
    raw = await _generate_with_retry(
        client, user_content, system_instruction, cached_content
    )
    results = parse_llm_response(raw)
    if not results:
        logger.error("Gemini returned no parseable JSON. Raw response:\n%s", raw)
        raise GeminiError(
            "Gemini returned a response that could not be parsed into a JSON "
            f"array. Raw response: {raw[:500]!r}"
        )
    return results


async def classify_with_gemini(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    file_serials: dict[str, str | None],
    component_catalog: list[str],
) -> list[dict]:
    """Classify the whole book with Gemini, fanning out into concurrent calls.

    The files are split into `GEMINI_CHUNK_SIZE`-sized chunks; each chunk is a
    separate request carrying the same system instruction + full TOC, and the
    chunks are dispatched concurrently (`asyncio.gather`) so their network
    round-trips overlap. A book that fits in one chunk makes a single call, as
    before. The merged classifications are returned in chunk order.

    Raises `GeminiError` with a clear message (and logs the full traceback) on
    any failure — missing key, network/auth error, bad model id, or unparsable
    response.
    """
    api_key = GEMINI_CONFIG["api_key"]
    if not api_key:
        raise GeminiError(
            "GEMINI_API_KEY is not set. Add it to your .env file "
            "or export it in the environment."
        )

    # The static rules become a (cacheable) system instruction reused by every
    # chunk; only the per-chunk file list changes in the user content.
    system_instruction = build_system_instruction(component_catalog)
    chunks = _chunk_files(
        file_heads, file_serials, int(GEMINI_CONCURRENCY["chunk_size"])
    )

    try:
        client = _get_client(api_key)
        # Create the explicit cache once, before fan-out, so all chunks share the
        # same server-side CachedContent instead of racing to create duplicates.
        cached_content = None
        if GEMINI_CACHE["use_explicit_cache"]:
            cached_content = await _get_or_create_explicit_cache(
                client, GEMINI_CONFIG["model"], system_instruction
            )

        if len(chunks) > 1:
            logger.info(
                "Fanning out %d files into %d concurrent Gemini calls "
                "(chunk_size=%s, max_concurrency=%s)",
                len(file_heads), len(chunks),
                GEMINI_CONCURRENCY["chunk_size"],
                GEMINI_CONCURRENCY["max_concurrency"],
            )

        # Bound how many chunk requests are in flight at once. Without this a
        # large book would fire every chunk simultaneously and risk 429 rate
        # limits (which then serialize behind retry backoff). A semaphore keeps
        # enough overlapping to hide latency while staying under the limit.
        max_concurrency = int(GEMINI_CONCURRENCY["max_concurrency"])
        semaphore = (
            asyncio.Semaphore(max_concurrency) if max_concurrency > 0 else None
        )

        async def _run_chunk(heads, serials):
            if semaphore is None:
                return await _classify_chunk(
                    client, publisher_code, book_code, toc_text,
                    heads, serials, system_instruction, cached_content,
                )
            async with semaphore:
                return await _classify_chunk(
                    client, publisher_code, book_code, toc_text,
                    heads, serials, system_instruction, cached_content,
                )

        chunk_results = await asyncio.gather(
            *(_run_chunk(heads, serials) for heads, serials in chunks)
        )
    except GeminiError:
        # Already a clear, typed message (e.g. unparsable chunk) — surface as-is.
        raise
    except Exception as exc:
        # Log the full traceback to the server console, then surface a clear,
        # typed error to the caller. Transient errors reaching here mean all
        # retries were exhausted.
        logger.exception("Gemini API call failed")
        raise GeminiError(
            f"Gemini API call failed ({type(exc).__name__}): {exc}"
        ) from exc

    # Merge the per-chunk arrays back into one, preserving chunk order.
    return [result for chunk in chunk_results for result in chunk]


async def reclassify_conflicts(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_contents: dict[str, str],
    file_serials: dict[str, str | None],
    component_catalog: list[str],
) -> list[dict]:
    """Re-classify a small set of files whose generated filenames collided.

    `file_contents` holds a deeper excerpt (more words than the first pass) of
    only the conflicting files. A single targeted LLM call re-derives each
    file's correct, distinct component from that content. Runs as one request
    (the conflict set is small — no fan-out) and never fabricates results:
    raises `GeminiError` on a failed or unparsable call so the caller can fall
    back to the original, conflict-marked classification.
    """
    api_key = GEMINI_CONFIG["api_key"]
    if not api_key:
        raise GeminiError(
            "GEMINI_API_KEY is not set. Add it to your .env file "
            "or export it in the environment."
        )

    system_instruction = build_system_instruction(component_catalog)
    user_content = build_conflict_user_content(
        publisher_code, book_code, toc_text, file_contents, file_serials
    )

    try:
        client = _get_client(api_key)
        cached_content = None
        if GEMINI_CACHE["use_explicit_cache"]:
            cached_content = await _get_or_create_explicit_cache(
                client, GEMINI_CONFIG["model"], system_instruction
            )
        raw = await _generate_with_retry(
            client, user_content, system_instruction, cached_content
        )
    except Exception as exc:
        logger.exception("Gemini conflict-resolution call failed")
        raise GeminiError(
            f"Gemini conflict-resolution call failed ({type(exc).__name__}): {exc}"
        ) from exc

    results = parse_llm_response(raw)
    if not results:
        logger.error(
            "Gemini conflict-resolution returned no parseable JSON. Raw:\n%s", raw
        )
        raise GeminiError(
            "Gemini conflict-resolution returned a response that could not be "
            f"parsed into a JSON array. Raw response: {raw[:500]!r}"
        )
    return results
