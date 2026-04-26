# Testing Instructions — Book Filename Classifier

## 1. Install & Start Ollama

```bash
# Pull the phi4 model
ollama pull phi4

# Start Ollama (if not already running)
ollama serve
```

## 2. Start the API

```bash
cd /Users/senthilkumarps/Downloads/experiments/projects/filename-classifier
uv run uvicorn classifier.main:app --reload
```

API will be available at: http://localhost:8000

## 3. Test with a Real Book Directory

```bash
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{
    "directory_path": "/path/to/your/book",
    "publisher_code": "ANP",
    "book_code": "LIWX"
  }'
```

## 4. Interactive API Docs

Open in browser: http://localhost:8000/docs

## 5. Run Unit Tests

```bash
# All tests
uv run pytest -v

# Single test file
uv run pytest tests/test_assembler.py -v

# Single test
uv run pytest tests/test_assembler.py::test_generate_filename_chapter -v
```

## 6. Switch LLM Model

Edit `src/classifier/config.py`:

```python
LLM_CONFIG = {
    "base_url": "http://localhost:11434/v1",
    "api_key": "ollama",
    "model": "phi4",       # change to "phi3.5", "qwen3", etc.
}
```

## 7. Add New Component Acronyms

Edit `src/classifier/config.py` — add entries to `COMPONENT_REGISTRY`:

```python
COMPONENT_REGISTRY = {
    ...
    "NEW": {"label": "New Component", "section": "frontmatter"},  # or backmatter/chapter
}
```
