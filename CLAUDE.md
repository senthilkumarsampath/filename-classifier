# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

```bash
# Install dependencies
uv sync

# Run the API server (Gemini backend, default at /classify)
# Requires GEMINI_API_KEY in a .env file (see Configuration below).
uv run uvicorn classifier.gemini.app:app --reload

# Run the API server (original Ollama/OpenAI backend)
uv run uvicorn classifier.main:app --reload
```

There is no automated test suite — `tests/` was removed deliberately. Verify changes by
running a backend against a real book package (`POST /classify`).

## Architecture

Single-pass FastAPI pipeline: `POST /classify` accepts a directory path + publisher/book codes, recursively scans for `.doc`/`.docx` (targets) and figure files, extracts the TOC document first to build a book map, reads the first 20 words from each document via `python-docx`, then makes a **single batch LLM call** with full context. The LLM returns a JSON array classifying all files. The assembler orders them (frontmatter → chapters → backmatter → index) and generates standardised filenames in `{publisher}_{seq}_{bookcode}_{component}.{ext}` format.

### Performance (concurrency + prompt caching)

- **Concurrent document reads** — `doc_reader.extract_heads_batch` reads every target `.docx` in a `ThreadPoolExecutor` (results keep input order; a `max_workers=1` fast path avoids pool overhead for a single file). Each router also reads the TOC concurrently with the batch. Local docx parsing is CPU-bound under the GIL, so the win there is small; the big payoff (measured ~20× on a simulated network mount) is when packages live on high-latency network/shared storage, where threads overlap the blocking reads. `open()`/read waits release the GIL, so threads — not processes — are the right tool (a process pool was slower in practice due to spawn/pickle overhead).
- **Prompt caching** — the prompt is split into a large *static* `system_instruction` (task, output schema, rules, component catalog — identical every call) and a small *per-request* user block (publisher/book codes, TOC, file list). Putting the static block first as a stable prefix lets Gemini 2.5+ apply **implicit** context caching automatically (no config), discounting the repeated tokens across calls. Explicit caching is available as an opt-in (see below). Caching is the main cost/latency lever on any single call.
- **Concurrent LLM calls (Gemini backend only)** — for large packages the single batch call is split into `GEMINI_CHUNK_SIZE`-file chunks (default 20) that are dispatched concurrently with `asyncio.gather` in `gemini/client.py`, then merged. Each chunk carries the same `system_instruction` **and full TOC**, so classification quality is unchanged (only the file list differs); the assembler re-orders the merged results, so chunk boundaries don't affect final ordering. A book that fits in one chunk makes a single call, exactly as before. Set `GEMINI_CHUNK_SIZE=0` to disable chunking. Tradeoff: each chunk re-sends the TOC + system prompt (mitigated by prompt caching), so this trades a little token cost for lower wall-clock latency when there are many files. The Ollama backend (`classifier.main:app`) still makes one batch call.

There are two interchangeable LLM backends that share the exact same pipeline, prompt, and parsing:
- **Gemini** (`classifier.gemini.app:app`) — calls the Google Gemini API. This is the default.
- **Ollama/OpenAI** (`classifier.main:app`) — the original local backend.

### Request payload

`POST /classify` (and the `/classify-gemini` alias) take a JSON body matching `ClassifyRequest` in `models.py` — three required strings:

```json
{
  "directory_path": "/path/to/book/folder",
  "publisher_code": "ANP",
  "book_code": "BK1"
}
```

Example call:

```bash
curl -X POST http://127.0.0.1:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/path/to/book/folder", "publisher_code": "ANP", "book_code": "BK1"}'
```

The response (`ClassifyResponse`) returns `book_code`, `publisher_code`, `total_files`, `classified_files[]` (each with `original_filename`, `new_filename`, `component_code`, `sequence`, `confidence`, `filename_conflict`, …), `unclassified[]`, and `prompt`.

- **`prompt`** — the full combined prompt (`build_prompt`: static system instruction + per-request user content) that drove the main classification. Populated by the **Gemini backend only**; `None` on the Ollama path.

### Filename-conflict fallback (Gemini backend)

When two files resolve to the **same** `new_filename`, the assembler marks the later one's `filename_conflict` (it does not alter the name). The Gemini router then runs a best-effort correction pass:

1. Collect both sides of every collision, read a **deeper excerpt** (`CONFLICT_READ_WORDS`, 250 words vs. the 20-word first pass) of those docs via `extract_heads_batch(..., max_words=250)`.
2. Make one targeted LLM call — `gemini/client.reclassify_conflicts` — that re-classifies just those files from the fuller content (`build_conflict_user_content` prepends a conflict-resolution note to the standard prompt).
3. Merge the corrections into `llm_results` and **re-assemble**, so corrected, distinct filenames take hold.

It is best-effort: if the re-classification call fails (`GeminiError`), the router logs and returns the original response with conflicts still marked — the request never fails because of the fallback. If the LLM still can't separate the files, any remaining collision stays marked in `filename_conflict`.

### Error responses (Gemini backend)

Instead of silently returning empty results, the Gemini backend surfaces failures clearly. The full traceback is logged to the server console, and the caller gets an HTTP error with a readable `detail`:

- `400` — `directory_path` does not exist or is not a directory
- `502` — Gemini call failed. The `detail` states the cause, e.g.:
  - `GEMINI_API_KEY is not set. Add it to your .env file ...`
  - `Gemini API call failed (ClientError): ...` (bad key, network, or wrong model id)
  - `Gemini returned a response that could not be parsed into a JSON array. Raw response: ...`

Example error body:

```json
{ "detail": "GEMINI_API_KEY is not set. Add it to your .env file or export it in the environment." }
```

## Key Modules

- `config.py` — Ollama LLM config and publisher dict (the component registry now lives in Azure Blob Storage — see `registry.py`)
- `registry.py` — downloads the component registry (acronym → label/section) from Azure Blob Storage at runtime via a connection string; caches it process-wide, hard-fails with `RegistryError` if unavailable
- `scanner.py` — recursive file discovery, buckets into documents/figures/other
- `toc_extractor.py` — finds and parses the TOC document
- `doc_reader.py` — extracts first 20 words from each `.docx`
- `llm_client.py` — builds prompt, calls Ollama, parses JSON response
- `assembler.py` — orders classified files, assigns sequence numbers, generates new filenames. Frontmatter is always `00`; chapters/parts take the number from their component code (or a filename serial); backmatter then continues from the **highest sequence a chapter/part actually received**, not from the number of chapter files — chapter numbering comes from document content and need not start at 1 (e.g. chapters running C002–C054 end at sequence 54, so backmatter starts at 55). The running counter also advances past any serial-derived sequence, so index and backmatter items can't reuse a number
- `router.py` — FastAPI endpoint wiring the pipeline together (Ollama backend)
- `gemini/` — self-contained Gemini backend subpackage (see below); nothing in the original modules imports from it, so the Ollama pipeline is unaffected

## Gemini Backend (`src/classifier/gemini/`)

Isolated subpackage that swaps only the model call — it reuses `llm_client.build_prompt` and `llm_client.parse_llm_response` so behaviour matches the Ollama path.

- `gemini/config.py` — `GEMINI_CONFIG`; loads a `.env` file via `python-dotenv`, reads `GEMINI_API_KEY` (or `GOOGLE_API_KEY`) and `GEMINI_MODEL` (default `gemini-2.5-flash`)
- `gemini/client.py` — `async def classify_with_gemini(...)`, an **async** counterpart of `classify_with_llm` using the `google-genai` SDK's async surface (`client.aio.models.generate_content`, `client.aio.caches.create`). Retry backoff uses `asyncio.sleep` and the explicit-cache map is guarded by an `asyncio.Lock`, so nothing blocks the event loop. On any failure it logs the full traceback and raises `GeminiError` with a clear message (missing key, auth/network error, bad model id, or unparsable response). Because it is a coroutine, callers must `await` it. A single `genai.Client` is hoisted to module scope via `_get_client(api_key)` (lazy, rebuilt only if the key changes) so the SDK's httpx connection pool — keep-alive sockets, TLS sessions — is reused across requests instead of rebuilt per call; tests can force a fresh build by setting `_client = None`. For large packages the batch is fanned out: `_chunk_files` splits the files into `GEMINI_CHUNK_SIZE` groups and `_classify_chunk` runs each as a concurrent request via `asyncio.gather`, with results merged in chunk order (see Concurrency above).
- `gemini/router.py` — serves `POST /classify` (default) and `POST /classify-gemini` (alias). The handler is `async def`: it `await`s `classify_with_gemini`, and offloads blocking work (`scan_directory`, `extract_toc_text`, `extract_heads_batch`) to threads via `asyncio.to_thread` + `asyncio.gather` so the LLM round-trip yields the loop to other requests
- `gemini/app.py` — FastAPI app mounting the Gemini router

### Configuration (`.env`)

The Gemini key is **not** stored in source. Create a `.env` file in the project root (it is gitignored):

```bash
# .env
GEMINI_API_KEY=your-key-here
GEMINI_MODEL=gemini-flash-latest   # optional
```

Get a key from https://aistudio.google.com/app/apikey. Real environment variables override `.env` values.

Note: `gemini-flash-latest` tracks the current recommended flash model, so it won't go stale. Some concrete ids (e.g. `gemini-2.5-flash`) may be blocked for newer API keys — if a call returns a 404 "not available", switch `GEMINI_MODEL` to `gemini-flash-latest` or `gemini-3.5-flash`.

#### Retry / backoff (optional)

The Gemini client automatically retries transient errors — `503` (model overloaded) and `429` (rate limit) — with exponential backoff (`delay = base * 2**attempt`, capped). Non-transient errors (404, auth, bad request) fail fast. Tunable via `.env`:

- `GEMINI_MAX_RETRIES` (default `4`; set `0` to disable)
- `GEMINI_RETRY_BASE_SECONDS` (default `2`)
- `GEMINI_RETRY_MAX_SECONDS` — backoff cap (default `30`)

Backoff can't create quota that doesn't exist: a persistent `429` still surfaces as a 502 after retries are exhausted (wait for the quota reset or enable billing).

#### Prompt caching (optional explicit cache)

`gemini/client.py` sends the static rules as a `system_instruction`, so **implicit** caching is always on (Gemini 2.5+, no config). You can additionally turn on **explicit** context caching, which uploads the instruction once as a named `CachedContent` and reuses it for a TTL — a guaranteed discount worth it for high-volume batch runs. Tunable via `.env`:

- `GEMINI_USE_EXPLICIT_CACHE` (default `false`; set `true` to enable)
- `GEMINI_CACHE_TTL_SECONDS` (default `3600`)

The client keeps a process-wide, thread-safe map of `(model, instruction-hash) → cache name` and reuses it until ~30s before expiry. If the instruction is below the model's minimum cacheable token count (~1024 for Flash), `caches.create` is rejected — the client logs and **falls back to implicit caching**, so enabling the flag is always safe.

#### Concurrency / fan-out (optional)

For large packages the Gemini backend splits the single batch call into concurrent per-chunk calls (see Performance above). Tunable via `.env`:

- `GEMINI_CHUNK_SIZE` (default `20`) — files per concurrent call. `0` disables chunking (always one batch call). Books that fit in one chunk make a single call regardless.

The explicit prompt cache (when enabled) is created **once** before fan-out and shared by every chunk, so concurrent chunks don't race to create duplicate caches.

## LLM Config

Ollama runs locally at `http://localhost:11434`. Model is configurable in `src/classifier/config.py` (`LLM_CONFIG["model"]`, currently `qwen3-coder:30b`). Switching to real OpenAI only requires changing `base_url` and `api_key`. The Gemini backend is configured separately via `.env` (see above).

## Debugging (VS Code)

`.vscode/launch.json` defines two debug configs (press **F5** after selecting one in the Run and Debug panel):

- **Debug: FastAPI (Gemini) /classify** — runs `classifier.gemini.app:app`
- **Debug: FastAPI (Ollama) /classify** — runs `classifier.main:app`

The debug configs intentionally omit `--reload`: uvicorn's reloader runs the app in a child process the debugger can't attach to, so breakpoints would not fire. Use `--reload` only for the normal run commands above.

## Component Registry (Azure Blob Storage)

The component registry maps acronyms (e.g. `TOC`, `BIB`, `C`) to `{label, section}`. It is **no longer hardcoded in `config.py`** — it lives as a JSON blob in Azure Blob Storage and is downloaded at runtime by `classifier.registry.get_component_registry()`. This lets the registry be updated centrally (upload a new blob) without a code change.

- **Canonical file** — `component_registry.json` at the project root is the source of truth. Edit it to add/change components, then upload it.
- **Upload** — done **manually** (Azure Portal / Storage Explorer / `az storage blob upload`): upload the edited `component_registry.json` over the configured blob. There is no upload script in the repo. Restart the app afterwards, or the cached copy from the previous download stays in use.
- **Runtime load** — `get_component_registry()` downloads once and caches process-wide (thread-safe). The routers call it (the Gemini router via `asyncio.to_thread` to keep the download off the event loop) and derive two things from the result.
- **Labels go in the prompt, not just codes** — `format_component_catalog()` renders each entry as `CODE = "Label" (section)` and that block is what the system instruction lists. Sending bare acronyms made the LLM invent expansions and pick the wrong component (it read `LIC` as "List of Contributors" when `LIC` is *List of Cases*; a contributor list is `CONT`). The prompt also forbids expanding a code's letters, requires the section listed for the chosen code, and requires every file to be returned — an unclear file gets the closest registry code with `confidence: "low"` rather than being dropped (legacy `.doc` files can't be read by `python-docx`, so those are classified from the filename alone). If a code still comes back that isn't in the registry, the assembler keeps the file but logs a warning naming the bogus code.
- **Registry section wins in the assembler** — routers pass `component_sections` (code → section) to `assemble()`; `_resolve_section` uses it to correct a known code the LLM filed in the wrong half of the book. Numbered `C/S/A` codes still come from their prefix, and `registry.AMBIGUOUS_SECTION_CODES` (`EPI`, `INT`, `CONT`) keep the LLM's TOC-derived section because their placement genuinely varies per book — an epigraph vs epilogue, an introduction vs outro, a contributor list in the prelims vs the backmatter. For those the registry supplies only the label; the prompt decides the section from the TOC, falling back to the file's position in the package's numbering when the TOC doesn't list the item.
- **Hard-fail, no fallback** — if the connection string is missing or the blob can't be fetched/parsed, `RegistryError` is raised and the endpoint returns **HTTP 502** with a clear `detail`. There is no local fallback: the blob is the single source of truth.

### Configuration (`.env`)

Add to the same `.env` used by the Gemini backend:

```bash
AZURE_STORAGE_CONNECTION_STRING=DefaultEndpointsProtocol=https;AccountName=...;AccountKey=...;EndpointSuffix=core.windows.net
AZURE_REGISTRY_CONTAINER=config                 # optional (default: config)
AZURE_REGISTRY_BLOB=component_registry.json     # optional (default: component_registry.json)
```

Real environment variables override `.env`. To run the endpoints offline without Azure, seed `classifier.registry._registry_cache` with the contents of the local `component_registry.json` before the first request.
