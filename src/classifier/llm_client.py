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
    "section": "<frontmatter|chapter|part|backmatter>",
    "confidence": "<high|medium|low>"
  }}
]

Available component codes: {component_codes}

Rules:
- Follow book order: frontmatter → chapters (in number order) → backmatter → index
- For chapters/units/modules use code format C001, C002, C003... ("C" is the base — append zero-padded number, e.g. C001)
- For parts/sections/interludes use code format S001, S002, S003... ("S" is the base — append zero-padded part number)
- For appendices/addenda use code format A001, A002, A003... ("A" is the base — append zero-padded number)
- Identifying parts vs chapters:
  - A file is a PART (section="part") when its filename contains "part" or "section", OR when its serial has an alpha suffix (e.g. "5a", "3b")
  - A file is a CHAPTER (section="chapter") only when its filename or content clearly describes a chapter
  - Never classify a part/section file as section="chapter"
- Serial numbers: some filenames include a serial in brackets e.g. [serial: 5a] or [serial: 13].
  The serial indicates position in the book but does NOT determine the component code:
  - Pure numeric serial (e.g. "3") → use as the item number within its section (chapter → C003, backmatter → position 3)
  - Alphanumeric serial (e.g. "5a") → this file is a part/section sitting just before chapter 5.
    The component code must reflect the part's own ordinal (e.g. if it is the 3rd part in the book, use S003).
    Do NOT derive the component code from the chapter number in the serial.
- Ambiguous codes — use the Table of Contents above to determine placement:
  - EPI: if it appears before the first chapter in the TOC → section="frontmatter" (Epigraph)
          if it appears after the last chapter → section="backmatter" (Epilogue)
  - INT: if it appears before the first chapter in the TOC → section="frontmatter" (Overview/Introduction)
          if it appears after the last chapter → section="backmatter" (Introduction/Outro)
- If a book has multiple indexes (e.g. index rerum, index nominum), classify each as IDX but give each a
  distinct component_label (e.g. "Index Rerum", "Index Nominum") — the assembler will assign each a unique sequence
- Index files must always be last in backmatter
- Do not classify figure or table files
- Return ONLY the JSON array, no explanation
"""


def build_prompt(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    file_serials: dict[str, str | None],
    component_codes: list[str],
) -> str:
    lines = []
    for name, head in file_heads.items():
        serial = file_serials.get(name)
        serial_hint = f" [serial: {serial}]" if serial else ""
        lines.append(f"- {name}{serial_hint}: {head}")
    file_context = "\n".join(lines)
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
    file_serials: dict[str, str | None],
    component_codes: list[str],
) -> list[dict]:
    """Send single batch classification request to Ollama. Returns [] on failure."""
    client = OpenAI(
        base_url=LLM_CONFIG["base_url"],
        api_key=LLM_CONFIG["api_key"],
    )
    prompt = build_prompt(publisher_code, book_code, toc_text, file_heads, file_serials, component_codes)
    try:
        response = client.chat.completions.create(
            model=LLM_CONFIG["model"],
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
        )
        raw = response.choices[0].message.content or ""
    except Exception:
        return []
    return parse_llm_response(raw)
