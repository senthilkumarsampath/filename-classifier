# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Development Commands

```bash
# Install dependencies
uv sync

# Run the API server
uv run uvicorn classifier.main:app --reload

# Run all tests
uv run pytest -v

# Run a single test file
uv run pytest tests/test_assembler.py -v

# Run a single test
uv run pytest tests/test_assembler.py::test_generate_filename_chapter -v
```

## Architecture

Single-pass FastAPI pipeline: `POST /classify` accepts a directory path + publisher/book codes, recursively scans for `.doc`/`.docx` (targets) and figure files, extracts the TOC document first to build a book map, reads the first 20 words from each document via `python-docx`, then makes a **single batch LLM call** to Ollama (`phi4` by default) with full context. The LLM returns a JSON array classifying all files. The assembler orders them (frontmatter → chapters → backmatter → index) and generates standardised filenames in `{publisher}_{seq}_{bookcode}_{component}.{ext}` format.

## Key Modules

- `config.py` — component registry (acronym → label/section), LLM config, publisher dict
- `scanner.py` — recursive file discovery, buckets into documents/figures/other
- `toc_extractor.py` — finds and parses the TOC document
- `doc_reader.py` — extracts first 20 words from each `.docx`
- `llm_client.py` — builds prompt, calls Ollama, parses JSON response
- `assembler.py` — orders classified files, assigns sequence numbers, generates new filenames
- `router.py` — FastAPI endpoint wiring the pipeline together

## LLM Config

Ollama runs locally at `http://localhost:11434`. Model is configurable in `src/classifier/config.py` (`LLM_CONFIG["model"]`). Currently set to `phi4`. Switching to real OpenAI only requires changing `base_url` and `api_key`.

## Component Registry

`COMPONENT_REGISTRY` in `config.py` maps acronyms (e.g. `PRE`, `BIB`, `C`) to labels and sections. Add new component types here when the client provides the full acronym list.
