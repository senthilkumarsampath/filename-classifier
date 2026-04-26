# Book Filename Classifier Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a FastAPI service that recursively scans a book manuscript directory, classifies each `.doc`/`.docx` file using a local LLM (Ollama), and returns a structured JSON response with standardized publisher filenames.

**Architecture:** Single-pass pipeline — scan → extract TOC → read doc heads → single LLM batch call → assemble sequence → return JSON. No regex; LLM receives full package context in one prompt.

**Tech Stack:** Python 3.12+, uv, FastAPI, uvicorn, python-docx, openai (Ollama-compatible), pydantic

---

## File Map

| File | Responsibility |
|---|---|
| `pyproject.toml` | uv project config, dependencies |
| `src/classifier/__init__.py` | Package marker |
| `src/classifier/config.py` | Component registry, LLM config, publisher dict |
| `src/classifier/models.py` | Pydantic request/response models |
| `src/classifier/scanner.py` | Recursive file discovery, bucket into doc/figure/other |
| `src/classifier/toc_extractor.py` | Find and parse TOC document via python-docx |
| `src/classifier/doc_reader.py` | Extract first 20 words from each .docx via python-docx |
| `src/classifier/llm_client.py` | Ollama client wrapper, prompt builder, response parser |
| `src/classifier/assembler.py` | Order classified files, assign sequences, generate new filenames |
| `src/classifier/router.py` | FastAPI `/classify` endpoint |
| `src/classifier/main.py` | FastAPI app entry point |
| `tests/test_scanner.py` | Scanner unit tests |
| `tests/test_toc_extractor.py` | TOC extractor unit tests |
| `tests/test_doc_reader.py` | Doc reader unit tests |
| `tests/test_assembler.py` | Assembler unit tests |
| `tests/test_router.py` | Router integration tests |

---

## Task 1: Initialise uv project

**Files:**
- Create: `pyproject.toml`
- Create: `src/classifier/__init__.py`
- Create: `tests/__init__.py`

- [ ] **Step 1: Initialise uv project**

```bash
cd /Users/senthilkumarps/Downloads/experiments/projects/filename-classifier
uv init --name classifier --python 3.12
```

Expected output: `pyproject.toml` created, `.python-version` created.

- [ ] **Step 2: Add dependencies**

```bash
uv add fastapi uvicorn python-docx openai pydantic
uv add --dev pytest pytest-asyncio httpx
```

Expected: `uv.lock` created, `.venv` populated.

- [ ] **Step 3: Create src layout**

```bash
mkdir -p src/classifier tests
touch src/classifier/__init__.py tests/__init__.py
```

- [ ] **Step 4: Update pyproject.toml for src layout**

Edit `pyproject.toml` so the `[tool.setuptools]` / package discovery points at `src/`. Replace the auto-generated `[build-system]` and add:

```toml
[project]
name = "classifier"
version = "0.1.0"
requires-python = ">=3.12"
dependencies = [
    "fastapi>=0.115.0",
    "uvicorn>=0.30.0",
    "python-docx>=1.1.0",
    "openai>=1.40.0",
    "pydantic>=2.7.0",
]

[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["src/classifier"]

[tool.pytest.ini_options]
asyncio_mode = "auto"
testpaths = ["tests"]
```

- [ ] **Step 5: Verify environment**

```bash
uv run python -c "import fastapi, docx, openai, pydantic; print('OK')"
```

Expected: `OK`

- [ ] **Step 6: Commit**

```bash
git init
git add pyproject.toml uv.lock src/classifier/__init__.py tests/__init__.py
git commit -m "chore: initialise uv project with dependencies"
```

---

## Task 2: Config — component registry and LLM settings

**Files:**
- Create: `src/classifier/config.py`

- [ ] **Step 1: Write the test**

Create `tests/test_config.py`:

```python
from classifier.config import COMPONENT_REGISTRY, LLM_CONFIG, PUBLISHER_DICT


def test_component_registry_has_required_keys():
    required = ["PRE", "TOC", "C", "BIB", "APP", "GLS", "IDX", "FIG"]
    for key in required:
        assert key in COMPONENT_REGISTRY, f"Missing component: {key}"


def test_component_registry_structure():
    for code, entry in COMPONENT_REGISTRY.items():
        assert "label" in entry, f"{code} missing label"
        assert "section" in entry, f"{code} missing section"
        assert entry["section"] in ("frontmatter", "chapter", "backmatter", "figure")


def test_llm_config_has_required_keys():
    assert "base_url" in LLM_CONFIG
    assert "api_key" in LLM_CONFIG
    assert "model" in LLM_CONFIG


def test_publisher_dict():
    assert "ANP" in PUBLISHER_DICT
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_config.py -v
```

Expected: `ModuleNotFoundError` or `ImportError`

- [ ] **Step 3: Write config.py**

```python
# src/classifier/config.py

COMPONENT_REGISTRY: dict[str, dict] = {
    # Frontmatter — all get sequence "00"
    "HLF": {"label": "Half Title",       "section": "frontmatter"},
    "TTL": {"label": "Title Page",        "section": "frontmatter"},
    "COP": {"label": "Copyright",         "section": "frontmatter"},
    "DED": {"label": "Dedication",        "section": "frontmatter"},
    "TOC": {"label": "Table of Contents", "section": "frontmatter"},
    "LOF": {"label": "List of Figures",   "section": "frontmatter"},
    "LOT": {"label": "List of Tables",    "section": "frontmatter"},
    "FOR": {"label": "Foreword",          "section": "frontmatter"},
    "PRE": {"label": "Preface",           "section": "frontmatter"},
    "ACK": {"label": "Acknowledgements",  "section": "frontmatter"},
    "ABB": {"label": "Abbreviations",     "section": "frontmatter"},
    "INT": {"label": "Introduction",      "section": "frontmatter"},
    # Chapters — sequence assigned by chapter number
    "C":   {"label": "Chapter",           "section": "chapter"},
    # Backmatter — sequence continues from last chapter
    "APP": {"label": "Appendix",          "section": "backmatter"},
    "BIB": {"label": "Bibliography",      "section": "backmatter"},
    "GLS": {"label": "Glossary",          "section": "backmatter"},
    "IDX": {"label": "Index",             "section": "backmatter"},
    "REF": {"label": "References",        "section": "backmatter"},
    "ANS": {"label": "Answers",           "section": "backmatter"},
    # Media — recognised but not renamed
    "FIG": {"label": "Figure",            "section": "figure"},
}

LLM_CONFIG: dict[str, str] = {
    "base_url": "http://localhost:11434/v1",
    "api_key": "ollama",
    "model": "phi4",
}

# Publisher code → human label (extend as needed)
PUBLISHER_DICT: dict[str, str] = {
    "ANP": "Publisher A",
}
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_config.py -v
```

Expected: 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/config.py tests/test_config.py
git commit -m "feat: add component registry and LLM config"
```

---

## Task 3: Pydantic models

**Files:**
- Create: `src/classifier/models.py`

- [ ] **Step 1: Write the test**

Create `tests/test_models.py`:

```python
from classifier.models import ClassifyRequest, ClassifiedFile, ClassifyResponse


def test_classify_request_valid():
    req = ClassifyRequest(
        directory_path="/tmp/book",
        publisher_code="ANP",
        book_code="LIWX",
    )
    assert req.directory_path == "/tmp/book"


def test_classified_file_figure_has_null_filename():
    f = ClassifiedFile(
        original_filename="fig1.tif",
        new_filename=None,
        component_type="figure",
        component_code="FIG",
        component_label="Figure",
        sequence=None,
        classification_method="extension",
        confidence="high",
    )
    assert f.new_filename is None


def test_classify_response_structure():
    resp = ClassifyResponse(
        book_code="LIWX",
        publisher_code="ANP",
        total_files=1,
        classified_files=[],
        unclassified=[],
    )
    assert resp.total_files == 1
```

- [ ] **Step 2: Run test to verify it fails**

```bash
uv run pytest tests/test_models.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write models.py**

```python
# src/classifier/models.py
from typing import Literal, Optional
from pydantic import BaseModel


class ClassifyRequest(BaseModel):
    directory_path: str
    publisher_code: str
    book_code: str


class ClassifiedFile(BaseModel):
    original_filename: str
    new_filename: Optional[str]
    component_type: str
    component_code: str
    component_label: str
    sequence: Optional[str]
    classification_method: Literal["llm", "extension"]
    confidence: Literal["high", "medium", "low"]


class UnclassifiedFile(BaseModel):
    original_filename: str
    reason: str


class ClassifyResponse(BaseModel):
    book_code: str
    publisher_code: str
    total_files: int
    classified_files: list[ClassifiedFile]
    unclassified: list[UnclassifiedFile]
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_models.py -v
```

Expected: 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/models.py tests/test_models.py
git commit -m "feat: add pydantic request/response models"
```

---

## Task 4: Scanner — recursive file discovery

**Files:**
- Create: `src/classifier/scanner.py`
- Create: `tests/test_scanner.py`

- [ ] **Step 1: Write the tests**

```python
# tests/test_scanner.py
import os
import tempfile
from pathlib import Path
from classifier.scanner import scan_directory, ScannedFiles


def _make_tree(tmp: str, files: list[str]):
    for f in files:
        p = Path(tmp) / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def test_scan_separates_documents():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["ch01.docx", "preface.doc", "sub/ch02.docx"])
        result = scan_directory(tmp)
        names = [Path(f).name for f in result.documents]
        assert sorted(names) == ["ch01.docx", "ch02.docx", "preface.doc"]


def test_scan_separates_figures():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["fig1.tif", "fig2.eps", "fig3.jpg"])
        result = scan_directory(tmp)
        names = [Path(f).name for f in result.figures]
        assert sorted(names) == ["fig1.tif", "fig2.eps", "fig3.jpg"]


def test_scan_puts_unknown_in_other():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["readme.txt", "data.csv"])
        result = scan_directory(tmp)
        names = [Path(f).name for f in result.other]
        assert sorted(names) == ["data.csv", "readme.txt"]


def test_scan_returns_absolute_paths():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["ch01.docx"])
        result = scan_directory(tmp)
        assert os.path.isabs(result.documents[0])
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_scanner.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write scanner.py**

```python
# src/classifier/scanner.py
from dataclasses import dataclass, field
from pathlib import Path

DOCUMENT_EXTENSIONS = {".doc", ".docx"}
FIGURE_EXTENSIONS = {".tif", ".tiff", ".eps", ".jpg", ".jpeg", ".png", ".gif", ".svg"}


@dataclass
class ScannedFiles:
    documents: list[str] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    other: list[str] = field(default_factory=list)


def scan_directory(directory_path: str) -> ScannedFiles:
    """Recursively scan directory and bucket files by type."""
    result = ScannedFiles()
    root = Path(directory_path).resolve()

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        abs_path = str(path)
        if ext in DOCUMENT_EXTENSIONS:
            result.documents.append(abs_path)
        elif ext in FIGURE_EXTENSIONS:
            result.figures.append(abs_path)
        else:
            result.other.append(abs_path)

    return result
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_scanner.py -v
```

Expected: 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/scanner.py tests/test_scanner.py
git commit -m "feat: add recursive directory scanner"
```

---

## Task 5: TOC Extractor

**Files:**
- Create: `src/classifier/toc_extractor.py`
- Create: `tests/test_toc_extractor.py`

- [ ] **Step 1: Write the tests**

```python
# tests/test_toc_extractor.py
import tempfile
from pathlib import Path
from docx import Document
from classifier.toc_extractor import find_toc_document, extract_toc_text


def _make_docx(path: str, paragraphs: list[str]):
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def test_find_toc_by_filename():
    with tempfile.TemporaryDirectory() as tmp:
        toc_path = str(Path(tmp) / "toc.docx")
        _make_docx(toc_path, ["Contents", "Chapter 1", "Chapter 2"])
        other_path = str(Path(tmp) / "ch01.docx")
        _make_docx(other_path, ["Chapter 1 text"])
        found = find_toc_document([toc_path, other_path])
        assert found == toc_path


def test_find_toc_returns_none_when_absent():
    with tempfile.TemporaryDirectory() as tmp:
        ch_path = str(Path(tmp) / "ch01.docx")
        _make_docx(ch_path, ["Chapter 1 text"])
        found = find_toc_document([ch_path])
        assert found is None


def test_extract_toc_text_returns_string():
    with tempfile.TemporaryDirectory() as tmp:
        toc_path = str(Path(tmp) / "toc.docx")
        _make_docx(toc_path, ["Contents", "Chapter 1...1", "Chapter 2...5"])
        text = extract_toc_text(toc_path)
        assert "Chapter 1" in text
        assert "Chapter 2" in text
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_toc_extractor.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write toc_extractor.py**

```python
# src/classifier/toc_extractor.py
import re
from pathlib import Path
from docx import Document

TOC_FILENAME_PATTERNS = re.compile(r"(toc|contents|table.?of.?contents)", re.IGNORECASE)


def find_toc_document(document_paths: list[str]) -> str | None:
    """Return path of the TOC document, or None if not found."""
    for path in document_paths:
        name = Path(path).stem
        if TOC_FILENAME_PATTERNS.search(name):
            return path
    return None


def extract_toc_text(toc_path: str) -> str:
    """Extract all text from TOC document as a single string."""
    doc = Document(toc_path)
    lines = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
    return "\n".join(lines)
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_toc_extractor.py -v
```

Expected: 3 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/toc_extractor.py tests/test_toc_extractor.py
git commit -m "feat: add TOC document finder and extractor"
```

---

## Task 6: Document Head Reader

**Files:**
- Create: `src/classifier/doc_reader.py`
- Create: `tests/test_doc_reader.py`

- [ ] **Step 1: Write the tests**

```python
# tests/test_doc_reader.py
import tempfile
from pathlib import Path
from docx import Document
from classifier.doc_reader import extract_head_words, extract_heads_batch


def _make_docx(path: str, paragraphs: list[str]):
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def test_extract_head_returns_max_20_words():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ch01.docx")
        long_text = " ".join([f"word{i}" for i in range(50)])
        _make_docx(path, [long_text])
        result = extract_head_words(path)
        assert len(result.split()) <= 20


def test_extract_head_captures_chapter_heading():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ch01.docx")
        _make_docx(path, ["Chapter 3: Advanced Topics", "This chapter covers..."])
        result = extract_head_words(path)
        assert "Chapter 3" in result


def test_extract_heads_batch_returns_dict():
    with tempfile.TemporaryDirectory() as tmp:
        p1 = str(Path(tmp) / "ch01.docx")
        p2 = str(Path(tmp) / "ch02.docx")
        _make_docx(p1, ["Chapter 1 Introduction"])
        _make_docx(p2, ["Chapter 2 Methods"])
        result = extract_heads_batch([p1, p2])
        assert "ch01.docx" in result
        assert "ch02.docx" in result


def test_extract_head_handles_empty_doc():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "empty.docx")
        _make_docx(path, [])
        result = extract_head_words(path)
        assert result == ""
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_doc_reader.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write doc_reader.py**

```python
# src/classifier/doc_reader.py
from pathlib import Path
from docx import Document


def extract_head_words(doc_path: str, max_words: int = 20) -> str:
    """Return the first max_words words from a .docx file."""
    try:
        doc = Document(doc_path)
    except Exception:
        return ""
    words: list[str] = []
    for para in doc.paragraphs:
        words.extend(para.text.split())
        if len(words) >= max_words:
            break
    return " ".join(words[:max_words])


def extract_heads_batch(document_paths: list[str]) -> dict[str, str]:
    """Return {filename: first_20_words} for each document."""
    return {
        Path(p).name: extract_head_words(p)
        for p in document_paths
    }
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_doc_reader.py -v
```

Expected: 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/doc_reader.py tests/test_doc_reader.py
git commit -m "feat: add document head word extractor"
```

---

## Task 7: LLM Client — Ollama wrapper and prompt builder

**Files:**
- Create: `src/classifier/llm_client.py`
- Create: `tests/test_llm_client.py`

- [ ] **Step 1: Write the tests**

```python
# tests/test_llm_client.py
import json
from classifier.llm_client import build_prompt, parse_llm_response


def test_build_prompt_contains_book_code():
    prompt = build_prompt(
        publisher_code="ANP",
        book_code="LIWX",
        toc_text="Chapter 1...1\nChapter 2...5",
        file_heads={"ch01.docx": "Chapter 1 Introduction", "bib.docx": "Bibliography"},
        component_codes=["C", "PRE", "BIB", "TOC"],
    )
    assert "LIWX" in prompt
    assert "ANP" in prompt
    assert "ch01.docx" in prompt
    assert "Chapter 1 Introduction" in prompt


def test_parse_llm_response_valid_json():
    raw = json.dumps([
        {
            "original_filename": "ch01.docx",
            "component_code": "C001",
            "component_label": "Chapter 1",
            "section": "chapter",
            "confidence": "high",
        }
    ])
    result = parse_llm_response(raw)
    assert len(result) == 1
    assert result[0]["component_code"] == "C001"


def test_parse_llm_response_extracts_json_from_markdown():
    raw = "Sure! Here is the result:\n```json\n" + json.dumps([
        {"original_filename": "pre.docx", "component_code": "PRE",
         "component_label": "Preface", "section": "frontmatter", "confidence": "high"}
    ]) + "\n```"
    result = parse_llm_response(raw)
    assert result[0]["component_code"] == "PRE"


def test_parse_llm_response_returns_empty_on_failure():
    result = parse_llm_response("not json at all")
    assert result == []
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_llm_client.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write llm_client.py**

```python
# src/classifier/llm_client.py
import json
import re
from openai import OpenAI
from classifier.config import LLM_CONFIG

PROMPT_TEMPLATE = """\
You are a publishing expert classifying manuscript files for a book package.

Book details:
- Publisher code: {publisher_code}
- Book code: {book_code}

Table of Contents (extracted from the package):
{toc_text}

Files in the package with their opening words:
{file_context}

Task: Classify each .doc/.docx file into its book component.
Return ONLY a valid JSON array with one object per file:
[
  {{
    "original_filename": "<exact filename>",
    "component_code": "<code from registry>",
    "component_label": "<human label e.g. Chapter 1>",
    "section": "<frontmatter|chapter|backmatter>",
    "confidence": "<high|medium|low>"
  }}
]

Available component codes: {component_codes}

Rules:
- Follow book order: frontmatter → chapters (in number order) → backmatter → index
- For chapters use code format C001, C002, C003...
- Index (IDX) must always be last in backmatter
- Do not classify figure files
- Return ONLY the JSON array, no explanation
"""


def build_prompt(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    component_codes: list[str],
) -> str:
    file_context = "\n".join(
        f"- {name}: {head}" for name, head in file_heads.items()
    )
    return PROMPT_TEMPLATE.format(
        publisher_code=publisher_code,
        book_code=book_code,
        toc_text=toc_text or "(no TOC found)",
        file_context=file_context,
        component_codes=", ".join(component_codes),
    )


def parse_llm_response(raw: str) -> list[dict]:
    """Extract JSON array from LLM response, handling markdown code fences."""
    # Strip markdown code fences if present
    match = re.search(r"```(?:json)?\s*(\[.*?\])\s*```", raw, re.DOTALL)
    if match:
        raw = match.group(1)
    else:
        # Try to find bare JSON array
        match = re.search(r"\[.*\]", raw, re.DOTALL)
        if match:
            raw = match.group(0)
    try:
        result = json.loads(raw)
        if isinstance(result, list):
            return result
    except (json.JSONDecodeError, ValueError):
        pass
    return []


def classify_with_llm(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    component_codes: list[str],
) -> list[dict]:
    """Send single batch classification request to Ollama."""
    client = OpenAI(
        base_url=LLM_CONFIG["base_url"],
        api_key=LLM_CONFIG["api_key"],
    )
    prompt = build_prompt(publisher_code, book_code, toc_text, file_heads, component_codes)
    response = client.chat.completions.create(
        model=LLM_CONFIG["model"],
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = response.choices[0].message.content or ""
    return parse_llm_response(raw)
```

- [ ] **Step 4: Run tests (no Ollama needed — tests only cover build/parse)**

```bash
uv run pytest tests/test_llm_client.py -v
```

Expected: 4 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/llm_client.py tests/test_llm_client.py
git commit -m "feat: add LLM client with prompt builder and response parser"
```

---

## Task 8: Assembler — sequence ordering and filename generation

**Files:**
- Create: `src/classifier/assembler.py`
- Create: `tests/test_assembler.py`

- [ ] **Step 1: Write the tests**

```python
# tests/test_assembler.py
from classifier.assembler import assemble, generate_filename
from classifier.models import ClassifiedFile


def test_generate_filename_chapter():
    result = generate_filename("ANP", "LIWX", "01", "C001", ".docx")
    assert result == "ANP_01_LIWX_C001.docx"


def test_generate_filename_frontmatter():
    result = generate_filename("ANP", "LIWX", "00", "PRE", ".docx")
    assert result == "ANP_00_LIWX_PRE.docx"


def test_assemble_orders_frontmatter_before_chapters():
    llm_results = [
        {"original_filename": "ch01.docx", "component_code": "C001",
         "component_label": "Chapter 1", "section": "chapter", "confidence": "high"},
        {"original_filename": "pre.docx", "component_code": "PRE",
         "component_label": "Preface", "section": "frontmatter", "confidence": "high"},
    ]
    result = assemble(llm_results, [], [], "ANP", "LIWX")
    types = [f.component_type for f in result.classified_files]
    assert types.index("frontmatter") < types.index("chapter")


def test_assemble_backmatter_continues_chapter_sequence():
    llm_results = [
        {"original_filename": "ch01.docx", "component_code": "C001",
         "component_label": "Chapter 1", "section": "chapter", "confidence": "high"},
        {"original_filename": "ch02.docx", "component_code": "C002",
         "component_label": "Chapter 2", "section": "chapter", "confidence": "high"},
        {"original_filename": "bib.docx", "component_code": "BIB",
         "component_label": "Bibliography", "section": "backmatter", "confidence": "high"},
    ]
    result = assemble(llm_results, [], [], "ANP", "LIWX")
    bib = next(f for f in result.classified_files if f.component_code == "BIB")
    assert bib.sequence == "03"


def test_assemble_index_is_always_last():
    llm_results = [
        {"original_filename": "ch01.docx", "component_code": "C001",
         "component_label": "Chapter 1", "section": "chapter", "confidence": "high"},
        {"original_filename": "idx.docx", "component_code": "IDX",
         "component_label": "Index", "section": "backmatter", "confidence": "high"},
        {"original_filename": "bib.docx", "component_code": "BIB",
         "component_label": "Bibliography", "section": "backmatter", "confidence": "high"},
    ]
    result = assemble(llm_results, [], [], "ANP", "LIWX")
    codes = [f.component_code for f in result.classified_files]
    assert codes[-1] == "IDX"


def test_assemble_figures_have_null_new_filename():
    result = assemble([], ["fig1.tif", "fig2.eps"], [], "ANP", "LIWX")
    for f in result.classified_files:
        assert f.new_filename is None


def test_assemble_unknown_files_go_to_unclassified():
    result = assemble([], [], ["readme.txt"], "ANP", "LIWX")
    assert len(result.unclassified) == 1
    assert result.unclassified[0].original_filename == "readme.txt"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_assembler.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write assembler.py**

```python
# src/classifier/assembler.py
from pathlib import Path
from classifier.models import ClassifiedFile, UnclassifiedFile, ClassifyResponse
from classifier.config import COMPONENT_REGISTRY

FIGURE_EXTENSIONS = {".tif", ".tiff", ".eps", ".jpg", ".jpeg", ".png", ".gif", ".svg"}


def generate_filename(
    publisher_code: str,
    book_code: str,
    sequence: str,
    component_code: str,
    ext: str,
) -> str:
    return f"{publisher_code}_{sequence}_{book_code}_{component_code}{ext}"


def _chapter_number_from_code(component_code: str) -> int:
    """Extract integer from C001 → 1."""
    digits = "".join(c for c in component_code if c.isdigit())
    return int(digits) if digits else 0


def assemble(
    llm_results: list[dict],
    figure_paths: list[str],
    other_paths: list[str],
    publisher_code: str,
    book_code: str,
) -> ClassifyResponse:
    frontmatter: list[dict] = []
    chapters: list[dict] = []
    backmatter: list[dict] = []
    index_items: list[dict] = []

    for item in llm_results:
        section = item.get("section", "")
        code = item.get("component_code", "")
        if section == "frontmatter":
            frontmatter.append(item)
        elif section == "chapter":
            chapters.append(item)
        elif section == "backmatter":
            if code == "IDX":
                index_items.append(item)
            else:
                backmatter.append(item)

    # Sort chapters by number
    chapters.sort(key=lambda x: _chapter_number_from_code(x.get("component_code", "")))

    # Last chapter sequence number determines backmatter start
    last_chapter_seq = len(chapters)

    classified: list[ClassifiedFile] = []

    # Frontmatter — all seq "00"
    for item in frontmatter:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, "00", component_code, ext),
            component_type="frontmatter",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence="00",
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Chapters
    for item in chapters:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        num = _chapter_number_from_code(component_code)
        seq = str(num).zfill(2)
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, component_code, ext),
            component_type="chapter",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence=seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Backmatter (continues from last chapter)
    for i, item in enumerate(backmatter, start=last_chapter_seq + 1):
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        seq = str(i).zfill(2)
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, component_code, ext),
            component_type="backmatter",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence=seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Index — always last
    index_seq = str(last_chapter_seq + len(backmatter) + 1).zfill(2)
    for item in index_items:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, index_seq, "IDX", ext),
            component_type="backmatter",
            component_code="IDX",
            component_label="Index",
            sequence=index_seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Figures — recognised, not renamed
    for path in figure_paths:
        fname = Path(path).name
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=None,
            component_type="figure",
            component_code="FIG",
            component_label="Figure",
            sequence=None,
            classification_method="extension",
            confidence="high",
        ))

    # Unknown files
    unclassified = [
        UnclassifiedFile(original_filename=Path(p).name, reason="Could not determine component type")
        for p in other_paths
    ]

    total = len(classified) + len(unclassified)
    return ClassifyResponse(
        book_code=book_code,
        publisher_code=publisher_code,
        total_files=total,
        classified_files=classified,
        unclassified=unclassified,
    )
```

- [ ] **Step 4: Run tests**

```bash
uv run pytest tests/test_assembler.py -v
```

Expected: 6 tests PASS

- [ ] **Step 5: Commit**

```bash
git add src/classifier/assembler.py tests/test_assembler.py
git commit -m "feat: add sequence assembler and filename generator"
```

---

## Task 9: Router and FastAPI app

**Files:**
- Create: `src/classifier/router.py`
- Create: `src/classifier/main.py`
- Create: `tests/test_router.py`

- [ ] **Step 1: Write the tests**

```python
# tests/test_router.py
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from docx import Document
from classifier.main import app

client = TestClient(app)


def _make_docx(path: str, text: str):
    doc = Document()
    doc.add_paragraph(text)
    doc.save(path)


def test_classify_returns_200():
    with tempfile.TemporaryDirectory() as tmp:
        _make_docx(str(Path(tmp) / "ch01.docx"), "Chapter 1 Introduction")
        mock_llm = [
            {"original_filename": "ch01.docx", "component_code": "C001",
             "component_label": "Chapter 1", "section": "chapter", "confidence": "high"}
        ]
        with patch("classifier.router.classify_with_llm", return_value=mock_llm):
            resp = client.post("/classify", json={
                "directory_path": tmp,
                "publisher_code": "ANP",
                "book_code": "LIWX",
            })
        assert resp.status_code == 200


def test_classify_response_has_required_fields():
    with tempfile.TemporaryDirectory() as tmp:
        _make_docx(str(Path(tmp) / "pre.docx"), "Preface This book")
        mock_llm = [
            {"original_filename": "pre.docx", "component_code": "PRE",
             "component_label": "Preface", "section": "frontmatter", "confidence": "high"}
        ]
        with patch("classifier.router.classify_with_llm", return_value=mock_llm):
            resp = client.post("/classify", json={
                "directory_path": tmp,
                "publisher_code": "ANP",
                "book_code": "LIWX",
            })
        data = resp.json()
        assert "classified_files" in data
        assert "unclassified" in data
        assert "total_files" in data


def test_classify_invalid_directory_returns_400():
    resp = client.post("/classify", json={
        "directory_path": "/nonexistent/path/xyz",
        "publisher_code": "ANP",
        "book_code": "LIWX",
    })
    assert resp.status_code == 400


def test_classify_new_filename_format():
    with tempfile.TemporaryDirectory() as tmp:
        _make_docx(str(Path(tmp) / "ch01.docx"), "Chapter 1 Introduction")
        mock_llm = [
            {"original_filename": "ch01.docx", "component_code": "C001",
             "component_label": "Chapter 1", "section": "chapter", "confidence": "high"}
        ]
        with patch("classifier.router.classify_with_llm", return_value=mock_llm):
            resp = client.post("/classify", json={
                "directory_path": tmp,
                "publisher_code": "ANP",
                "book_code": "LIWX",
            })
        files = resp.json()["classified_files"]
        ch = next(f for f in files if f["component_code"] == "C001")
        assert ch["new_filename"] == "ANP_01_LIWX_C001.docx"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
uv run pytest tests/test_router.py -v
```

Expected: `ImportError`

- [ ] **Step 3: Write router.py**

```python
# src/classifier/router.py
from pathlib import Path
from fastapi import APIRouter, HTTPException
from classifier.models import ClassifyRequest, ClassifyResponse
from classifier.scanner import scan_directory
from classifier.toc_extractor import find_toc_document, extract_toc_text
from classifier.doc_reader import extract_heads_batch
from classifier.llm_client import classify_with_llm
from classifier.assembler import assemble
from classifier.config import COMPONENT_REGISTRY

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest) -> ClassifyResponse:
    if not Path(request.directory_path).is_dir():
        raise HTTPException(status_code=400, detail="directory_path does not exist or is not a directory")

    scanned = scan_directory(request.directory_path)

    toc_path = find_toc_document(scanned.documents)
    toc_text = extract_toc_text(toc_path) if toc_path else ""

    # Exclude TOC from classification targets
    docs_to_classify = [p for p in scanned.documents if p != toc_path]

    file_heads = extract_heads_batch(docs_to_classify)

    component_codes = list(COMPONENT_REGISTRY.keys())
    llm_results = classify_with_llm(
        publisher_code=request.publisher_code,
        book_code=request.book_code,
        toc_text=toc_text,
        file_heads=file_heads,
        component_codes=component_codes,
    )

    return assemble(
        llm_results=llm_results,
        figure_paths=scanned.figures,
        other_paths=scanned.other,
        publisher_code=request.publisher_code,
        book_code=request.book_code,
    )
```

- [ ] **Step 4: Write main.py**

```python
# src/classifier/main.py
from fastapi import FastAPI
from classifier.router import router

app = FastAPI(title="Book Filename Classifier", version="0.1.0")
app.include_router(router)
```

- [ ] **Step 5: Run tests**

```bash
uv run pytest tests/test_router.py -v
```

Expected: 4 tests PASS

- [ ] **Step 6: Run full test suite**

```bash
uv run pytest -v
```

Expected: All tests PASS

- [ ] **Step 7: Commit**

```bash
git add src/classifier/router.py src/classifier/main.py tests/test_router.py
git commit -m "feat: add FastAPI router and app entry point"
```

---

## Task 10: Update CLAUDE.md

**Files:**
- Modify: `CLAUDE.md`

- [ ] **Step 1: Update CLAUDE.md with actual project commands**

Replace the contents of `CLAUDE.md` with:

```markdown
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
```

- [ ] **Step 2: Commit**

```bash
git add CLAUDE.md
git commit -m "docs: update CLAUDE.md with actual project commands and architecture"
```

---

## Running the API

Once all tasks are complete:

```bash
# Ensure Ollama is running with phi4
ollama pull phi4
ollama serve

# Start the API
uv run uvicorn classifier.main:app --reload

# Test with curl
curl -X POST http://localhost:8000/classify \
  -H "Content-Type: application/json" \
  -d '{"directory_path": "/path/to/book", "publisher_code": "ANP", "book_code": "LIWX"}'
```
