# Book Filename Classifier — Design Spec

**Date:** 2026-03-26
**Status:** Approved

---

## Overview

A FastAPI service that accepts a directory path containing a book manuscript package, recursively scans it, classifies each `.doc`/`.docx` file into its book component type (chapter, frontmatter, backmatter, etc.), and returns a structured JSON response with standardized new filenames following the publisher naming convention.

---

## Input

**Endpoint:** `POST /classify`

**Payload:**
```json
{
  "directory_path": "/path/to/book/package",
  "publisher_code": "ANP",
  "book_code": "LIWX"
}
```

- `publisher_code` and `book_code` are provided by the client at runtime. During development they are maintained as a hardcoded dict.
- The API recursively scans all subdirectories under `directory_path`.

---

## File Scope

| File type | Behaviour |
|---|---|
| `.doc`, `.docx` | Primary targets — classified and renamed |
| `.tif`, `.eps`, `.jpg`, `.jpeg`, `.png`, `.gif`, `.svg` | Recognized as figures — classified but `new_filename` is `null` |
| All other types | Included in response as `unclassified` |

---

## Classification Pipeline

```
POST /classify
      │
      ▼
1. Scanner
      │  Recursively walks directory_path
      │  Buckets files: text documents / figures / other
      ▼
2. TOC Extractor
      │  Identifies TOC document by filename pattern + content heuristic
      │  Parses it with python-docx to build ordered book map:
      │    { component_label → chapter_number / position }
      ▼
3. Document Head Extractor
      │  For each .doc/.docx: reads first 20 words via python-docx
      │  Used as context to identify chapter number in the LLM prompt
      ▼
4. LLM Batch Classifier (single Ollama call)
      │  Sends one prompt containing:
      │    - Full file list
      │    - TOC map
      │    - First 20 words per document
      │  Receives JSON array classifying every file
      ▼
5. Sequence Assembler
      │  Orders results: frontmatter (seq=00) → chapters (seq=01..N)
      │                  → backmatter (seq continues from last chapter)
      │  Assigns sequence numbers
      │  Generates new_filename per naming convention
      ▼
6. Response Builder
      └── Returns structured JSON
```

---

## Naming Convention

**Format:** `{publisher_code}_{seq}_{book_code}_{component_code}.{ext}`

**Examples:**
```
ANP_00_LIWX_PRE.docx       ← Preface (frontmatter, seq=00)
ANP_00_LIWX_TOC.docx       ← Table of Contents (frontmatter, seq=00)
ANP_01_LIWX_C001.docx      ← Chapter 1
ANP_07_LIWX_C007.docx      ← Chapter 7
ANP_07a_LIWX_C007.docx     ← Sub-part starting after Chapter 7
ANP_08_LIWX_BIB.docx       ← Bibliography (backmatter, continues sequence)
ANP_09_LIWX_APP.docx       ← Appendix
ANP_10_LIWX_GLS.docx       ← Glossary
ANP_11_LIWX_IDX.docx       ← Index (always last)
```

**Sequencing rules:**
- All frontmatter components → `seq = 00`
- Chapters → `seq = 01, 02, 03...` (zero-padded)
- Parts/sub-sections after a chapter → `seq = 07a, 07b...`
- Backmatter → sequence continues from last chapter number
- Index → always the last sequence number in backmatter

---

## Component Registry

Configurable dict — client will supply the full acronym list. Initial known entries:

```python
COMPONENT_REGISTRY = {
    # Frontmatter (seq_group: "00")
    "HLF":  {"label": "Half Title",         "section": "frontmatter"},
    "TTL":  {"label": "Title Page",          "section": "frontmatter"},
    "COP":  {"label": "Copyright",           "section": "frontmatter"},
    "DED":  {"label": "Dedication",          "section": "frontmatter"},
    "TOC":  {"label": "Table of Contents",   "section": "frontmatter"},
    "LOF":  {"label": "List of Figures",     "section": "frontmatter"},
    "LOT":  {"label": "List of Tables",      "section": "frontmatter"},
    "FOR":  {"label": "Foreword",            "section": "frontmatter"},
    "PRE":  {"label": "Preface",             "section": "frontmatter"},
    "ACK":  {"label": "Acknowledgements",    "section": "frontmatter"},
    "ABB":  {"label": "Abbreviations",       "section": "frontmatter"},
    "INT":  {"label": "Introduction",        "section": "frontmatter"},

    # Chapters (seq_group: "auto")
    "C":    {"label": "Chapter",             "section": "chapter"},

    # Backmatter (seq_group: "auto", continues from last chapter)
    "APP":  {"label": "Appendix",            "section": "backmatter"},
    "BIB":  {"label": "Bibliography",        "section": "backmatter"},
    "GLS":  {"label": "Glossary",            "section": "backmatter"},
    "IDX":  {"label": "Index",               "section": "backmatter"},
    "REF":  {"label": "References",          "section": "backmatter"},
    "ANS":  {"label": "Answers",             "section": "backmatter"},

    # Media (not renamed)
    "FIG":  {"label": "Figure",              "section": "figure"},
}
```

---

## LLM Integration

- **Runtime:** Ollama (local inference)
- **Default model:** `phi4` (configurable)
- **Fallback model:** `phi3.5` (lighter/faster)
- **Client:** `openai` Python package pointed at Ollama base URL

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:11434/v1",
    api_key="ollama"
)
```

**Config (switchable between local and remote):**
```python
LLM_CONFIG = {
    "base_url": "http://localhost:11434/v1",
    "api_key": "ollama",
    "model": "phi4"
}
```

**Prompt strategy:** Single batch call with full package context:
```
You are a publishing expert classifying manuscript files.

Book details:
- Publisher: {publisher_code}
- Book code: {book_code}

Table of Contents (extracted from package):
{toc_map}

Files in package with their first 20 words:
{file_context_list}

Classify each .doc/.docx file. Return a JSON array:
[
  {
    "original_filename": "...",
    "component_code": "C001",
    "component_label": "Chapter 1",
    "section": "chapter",
    "confidence": "high|medium|low"
  }
]

Follow the book sequence: frontmatter → chapters → backmatter → index.
Use these component codes: {component_registry_keys}
```

---

## JSON Response

```json
{
  "book_code": "LIWX",
  "publisher_code": "ANP",
  "total_files": 24,
  "classified_files": [
    {
      "original_filename": "preface.docx",
      "new_filename": "ANP_00_LIWX_PRE.docx",
      "component_type": "frontmatter",
      "component_code": "PRE",
      "component_label": "Preface",
      "sequence": "00",
      "classification_method": "llm",
      "confidence": "high"
    },
    {
      "original_filename": "ch01_final.docx",
      "new_filename": "ANP_01_LIWX_C001.docx",
      "component_type": "chapter",
      "component_code": "C001",
      "component_label": "Chapter 1",
      "sequence": "01",
      "classification_method": "llm",
      "confidence": "high"
    },
    {
      "original_filename": "fig1-2.tif",
      "new_filename": null,
      "component_type": "figure",
      "component_code": "FIG",
      "component_label": "Figure",
      "sequence": null,
      "classification_method": "extension",
      "confidence": "high"
    }
  ],
  "unclassified": [
    {
      "original_filename": "notes_draft.docx",
      "reason": "Could not determine component type"
    }
  ]
}
```

---

## Project Structure

```
projects/
├── pyproject.toml          # uv project config
├── src/
│   └── classifier/
│       ├── main.py         # FastAPI app entry point
│       ├── router.py       # /classify endpoint
│       ├── scanner.py      # Recursive file discovery
│       ├── toc_extractor.py # TOC parsing with python-docx
│       ├── doc_reader.py   # First 20 words extractor
│       ├── llm_client.py   # Ollama/OpenAI client wrapper
│       ├── assembler.py    # Sequence ordering + filename generation
│       ├── config.py       # LLM config, component registry, publisher dict
│       └── models.py       # Pydantic request/response models
└── tests/
    └── test_classifier.py
```

---

## Key Dependencies

```toml
[project]
dependencies = [
    "fastapi",
    "uvicorn",
    "python-docx",
    "openai",
    "pydantic",
]
```

---

## Out of Scope (v1)

- Renaming figures or media files
- Writing/copying renamed files to disk (response only — no file operations)
- Authentication
- Async job queue for large packages
