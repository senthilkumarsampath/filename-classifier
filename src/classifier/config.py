# src/classifier/config.py

# The component registry (acronym → {label, section}) is no longer defined here.
# It lives as a JSON blob in Azure Blob Storage and is downloaded at runtime —
# see `classifier.registry.get_component_registry`. The canonical contents are
# kept in `component_registry.json` at the project root (upload it with
# `scripts/upload_registry.py`).

LLM_CONFIG: dict[str, str] = {
    "base_url": "http://localhost:11434/v1",
    "api_key": "ollama",
    "model": "qwen3-coder:30b",
}

# Publisher code → human label (extend as needed)
PUBLISHER_DICT: dict[str, str] = {
    "ANP": "Publisher A",
}
