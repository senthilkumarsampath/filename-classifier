# src/classifier/registry.py
"""Load the component registry from Azure Blob Storage.

The `COMPONENT_REGISTRY` (acronym → {label, section}) is no longer hardcoded in
source — it lives as a JSON blob in Azure Blob Storage and is downloaded at
runtime. This lets the registry be updated centrally (upload a new blob) without
a code change or redeploy.

Authentication uses an **account connection string** (`AZURE_STORAGE_CONNECTION_STRING`),
read from a `.env` file or the real environment. Which blob to read is
configured with `AZURE_REGISTRY_CONTAINER` / `AZURE_REGISTRY_BLOB`.

The download is **hard-fail**: if the connection string is missing, or the blob
can't be fetched or parsed, `get_component_registry()` raises `RegistryError`.
There is no local fallback — the blob is the single source of truth. The result
is cached process-wide after the first successful download.

Upload the registry file with `scripts/upload_registry.py` (or any Azure tool);
the canonical contents live in `component_registry.json` at the project root.
"""
import json
import logging
import os
import threading

from dotenv import load_dotenv

# Load .env if present; real environment variables always win (override=False).
load_dotenv(override=False)

logger = logging.getLogger(__name__)


class RegistryError(RuntimeError):
    """Raised when the component registry can't be loaded from Azure Blob Storage.

    Carries a clear message (missing connection string, download failure, or
    unparsable blob). Routers convert this into an HTTP 502 so the caller sees
    exactly what went wrong instead of a silent empty registry.
    """


AZURE_REGISTRY_CONFIG: dict[str, str] = {
    "connection_string": os.environ.get("AZURE_STORAGE_CONNECTION_STRING", ""),
    "container": os.environ.get("AZURE_REGISTRY_CONTAINER", "config"),
    "blob": os.environ.get("AZURE_REGISTRY_BLOB", "component_registry.json"),
}

# Process-wide cache of the downloaded registry, guarded so concurrent requests
# don't each hit the network on a cold start.
_registry_cache: dict[str, dict] | None = None
_registry_lock = threading.Lock()


def _download_registry_json() -> str:
    """Download the raw registry JSON text from the configured blob.

    Raises RegistryError with a clear message on any failure (missing config,
    auth/network error, missing container/blob).
    """
    conn = AZURE_REGISTRY_CONFIG["connection_string"]
    if not conn:
        raise RegistryError(
            "AZURE_STORAGE_CONNECTION_STRING is not set. Add it to your .env file "
            "or export it in the environment so the component registry can be "
            "downloaded from Azure Blob Storage."
        )

    container = AZURE_REGISTRY_CONFIG["container"]
    blob = AZURE_REGISTRY_CONFIG["blob"]

    # Imported lazily so the package imports without azure-storage-blob installed
    # (e.g. in unit tests that stub get_component_registry).
    try:
        from azure.storage.blob import BlobServiceClient
    except ImportError as exc:  # pragma: no cover - dependency missing
        raise RegistryError(
            "azure-storage-blob is not installed. Run `uv sync` (it is a project "
            "dependency) to enable loading the component registry from Blob Storage."
        ) from exc

    try:
        service = BlobServiceClient.from_connection_string(conn)
        blob_client = service.get_blob_client(container=container, blob=blob)
        return blob_client.download_blob().readall().decode("utf-8")
    except Exception as exc:
        logger.exception("Failed to download component registry from Azure Blob")
        raise RegistryError(
            f"Could not download the component registry blob "
            f"'{container}/{blob}' from Azure ({type(exc).__name__}): {exc}"
        ) from exc


def _parse_registry(raw: str) -> dict[str, dict]:
    """Parse and validate the registry JSON. Raises RegistryError if malformed."""
    try:
        data = json.loads(raw)
    except (json.JSONDecodeError, ValueError) as exc:
        raise RegistryError(
            f"Component registry blob is not valid JSON: {exc}"
        ) from exc

    if not isinstance(data, dict) or not data:
        raise RegistryError(
            "Component registry blob must be a non-empty JSON object mapping "
            "component codes to {label, section}."
        )
    for code, entry in data.items():
        if not isinstance(entry, dict) or "label" not in entry or "section" not in entry:
            raise RegistryError(
                f"Component registry entry '{code}' must be an object with "
                "'label' and 'section' keys."
            )
    return data


def get_component_registry(*, force_reload: bool = False) -> dict[str, dict]:
    """Return the component registry, downloading it from Blob Storage once.

    The first call downloads and caches the registry; later calls return the
    cached copy. Pass `force_reload=True` to re-download (e.g. after the blob was
    updated). Raises `RegistryError` on any failure — there is no local fallback.
    """
    global _registry_cache
    if _registry_cache is not None and not force_reload:
        return _registry_cache

    with _registry_lock:
        # Re-check inside the lock: another thread may have loaded it while we waited.
        if _registry_cache is not None and not force_reload:
            return _registry_cache
        registry = _parse_registry(_download_registry_json())
        logger.info(
            "Loaded component registry from Azure Blob (%s/%s): %d components",
            AZURE_REGISTRY_CONFIG["container"], AZURE_REGISTRY_CONFIG["blob"],
            len(registry),
        )
        _registry_cache = registry
        return _registry_cache


def get_component_codes(*, force_reload: bool = False) -> list[str]:
    """Return just the registry's component codes (keys)."""
    return list(get_component_registry(force_reload=force_reload).keys())


# Codes whose section genuinely depends on where the item sits in the book — the
# LLM decides these from the TOC (or, when the TOC is silent, from the file's
# position in the package), so the registry's section must NOT override them:
#   EPI  — Epigraph (frontmatter) vs Epilogue (backmatter)
#   INT  — Introduction/Overview up front vs Introduction/Outro at the back
#   CONT — a List of Contributors is prelims in some books, backmatter in others
# The registry still supplies each code's label; only the section is left open.
AMBIGUOUS_SECTION_CODES = frozenset({"EPI", "INT", "CONT"})


def format_component_catalog(registry: dict[str, dict]) -> list[str]:
    """Render the registry as prompt lines: `CODE = "Label" (section)`.

    The prompt has to carry each code's *meaning*, not just its acronym. Several
    codes are not guessable from their letters — `LIC` is "List of Cases", not
    "List of Contributors" (that is `CONT`) — and an LLM shown bare codes invents
    an expansion and picks the wrong component.
    """
    return [
        f'{code} = "{entry.get("label", "")}" ({entry.get("section", "")})'
        for code, entry in registry.items()
    ]


def get_component_catalog(*, force_reload: bool = False) -> list[str]:
    """Return the registry as `CODE = "Label" (section)` lines for the prompt."""
    return format_component_catalog(get_component_registry(force_reload=force_reload))


def get_component_sections(*, force_reload: bool = False) -> dict[str, str]:
    """Return code → registry-declared section (used to correct the LLM's guess)."""
    return {
        code: entry.get("section", "")
        for code, entry in get_component_registry(force_reload=force_reload).items()
    }
