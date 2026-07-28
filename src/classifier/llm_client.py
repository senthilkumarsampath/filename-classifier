# src/classifier/llm_client.py
import json
import re
from openai import OpenAI
from classifier.config import LLM_CONFIG

# The prompt is split into two parts so LLM backends can exploit prompt caching:
#
#   SYSTEM_INSTRUCTION_TEMPLATE — the large, *static* block (task description,
#       output schema, classification rules, component codes). It is identical
#       for every request against the same registry, so it forms a stable prefix
#       that Gemini's implicit context cache (and explicit caching) can reuse
#       across calls, cutting cost and latency on the repeated tokens.
#
#   USER_CONTENT_TEMPLATE — the small, *per-request* block (publisher/book
#       codes, this package's TOC, and the file list). This changes every call
#       and is never cached.
#
# Keeping the static content first and the volatile content last is what makes
# prefix caching effective — a cache only helps when the leading tokens match.
SYSTEM_INSTRUCTION_TEMPLATE = """\
You are a publishing expert classifying manuscript files for a book package.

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

Component registry — the ONLY codes you may use, in the form
CODE = "Label" (section):
{component_catalog}

Rules:
- THE REGISTRY ABOVE IS AUTHORITATIVE. Pick the code whose "Label" matches what the
  document actually is, then copy that code and its section EXACTLY as listed.
- NEVER expand a code's letters to guess its meaning — the acronyms are not
  self-explanatory and guessing produces the wrong component. For example
  LIC = "List of Cases" (frontmatter); a list of contributors is CONT (backmatter),
  and biographical notes about contributors are ATC.
- EVERY .doc/.docx file in the list below must appear exactly once in your output.
  If no label is an obvious match, pick the CLOSEST code from the registry and set
  "confidence": "low". Never drop a file, and never emit a code that is not listed
  above (there is no PRELIMS_TTL, for instance — a title page is PRELIMS_INFO).
- Some files (especially legacy .doc) have an empty or unreadable excerpt. Classify
  those from their filename alone with "confidence": "low" or "medium" — e.g. a
  generic "Prelims" / "Front matter" file is the frontmatter title-page component.
- Follow book order: frontmatter → chapters (in number order) → backmatter → index
- CHAPTER/PART/APPENDIX NUMBER COMES FROM THE CONTENT, NOT THE FILENAME.
  The opening words state the real number (e.g. "Chapter 2 Comparative Methods ...").
  Use that number for the component code. A leading number in the filename
  (e.g. "01 Comparative Methods.docx") is just a sort order and is often WRONG —
  never use it as the chapter number when the content states a different one.
  Example: file "01 Comparative Methods.docx" with content "Chapter 2 Comparative
  Methods ..." → component_code C002 (Chapter 2), NOT C001.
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
- "section" must be the section the registry lists for the chosen code (numbered
  C/S/A codes use chapter/part/backmatter as above). The ONLY codes whose section
  you decide yourself are EPI, INT and CONT:
- Ambiguous codes — use the Table of Contents to determine placement:
  - EPI: if it appears before the first chapter in the TOC → section="frontmatter" (Epigraph)
          if it appears after the last chapter → section="backmatter" (Epilogue)
  - INT: if it appears before the first chapter in the TOC → section="frontmatter" (Overview/Introduction)
          if it appears after the last chapter → section="backmatter" (Introduction/Outro)
  - CONT: a List of Contributors is prelims in some books and backmatter in others.
          Before the first chapter in the TOC → section="frontmatter";
          after the last chapter → section="backmatter".
  - If the TOC does not mention an ambiguous item at all, decide from where the file
    sits in the package: a filename that shares the prelims numbering of the other
    frontmatter files (e.g. "00d ..." alongside "00a ...", "00b ...", "00e ...")
    is frontmatter; one that follows the last chapter's numbering is backmatter.
- If a book has multiple indexes (e.g. index rerum, index nominum), classify each as IDX but give each a
  distinct component_label (e.g. "Index Rerum", "Index Nominum") — the assembler will assign each a unique sequence
- Index files must always be last in backmatter
- Do not classify figure or table files
- Return ONLY the JSON array, no explanation
"""

USER_CONTENT_TEMPLATE = """\
Book details:
- Publisher code: {publisher_code}
- Book code: {book_code}

Table of Contents (extracted from the package):
{toc_text}

Files in the package with their opening words:
{file_context}
"""


def _format_file_context(
    file_heads: dict[str, str],
    file_serials: dict[str, str | None] | None,
) -> str:
    file_serials = file_serials or {}
    lines = []
    for name, head in file_heads.items():
        serial = file_serials.get(name)
        serial_hint = f" [serial: {serial}]" if serial else ""
        lines.append(f"- {name}{serial_hint}: {head}")
    return "\n".join(lines)


def build_system_instruction(component_catalog: list[str]) -> str:
    """Return the static instruction block (stable prefix for prompt caching).

    `component_catalog` holds one `CODE = "Label" (section)` line per registry
    entry (see `classifier.registry.format_component_catalog`) — codes alone are
    not enough, the model needs each code's label to choose the right one.
    """
    return SYSTEM_INSTRUCTION_TEMPLATE.format(
        component_catalog="\n".join(f"- {line}" for line in component_catalog),
    )


def build_user_content(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    file_serials: dict[str, str | None] | None = None,
) -> str:
    """Return the per-request content block (never cached — changes every call)."""
    return USER_CONTENT_TEMPLATE.format(
        publisher_code=publisher_code,
        book_code=book_code,
        toc_text=toc_text or "(no TOC found)",
        file_context=_format_file_context(file_heads, file_serials),
    )


# Prepended to the user content on the conflict-resolution fallback pass. The
# first classification produced two files with the SAME generated filename; this
# pass re-reads a deeper slice of their content so the LLM can tell them apart.
CONFLICT_RESOLUTION_NOTE = """\
CONFLICT RESOLUTION PASS — read carefully:
The files below were classified in a way that produced DUPLICATE target
filenames (a collision — two files mapped to the same component_code and
position). A deeper excerpt of each file's content is included this time.

Re-examine each file and assign it its CORRECT and DISTINCT component:
- Two files must NOT share the same component_code + position.
- Use the chapter / part / unit / appendix number stated IN THE CONTENT to
  decide each file's ordinal (e.g. content that reads "Chapter 3 ..." → C003).
- Keep the same JSON output schema and rules as the main task.
"""


def build_conflict_user_content(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    file_serials: dict[str, str | None] | None = None,
) -> str:
    """User content for the conflict-resolution pass (deeper content + a note)."""
    return CONFLICT_RESOLUTION_NOTE + "\n" + build_user_content(
        publisher_code, book_code, toc_text, file_heads, file_serials
    )


def build_prompt(
    publisher_code: str,
    book_code: str,
    toc_text: str,
    file_heads: dict[str, str],
    file_serials: dict[str, str | None] | None = None,
    component_catalog: list[str] | None = None,
) -> str:
    """Build the full single-string prompt (system instruction + user content).

    Backends that support a separate system role (e.g. Gemini) should instead
    call `build_system_instruction` and `build_user_content` so the static
    prefix can be cached; this helper keeps the combined form for the Ollama
    path and for tests.
    """
    return (
        build_system_instruction(component_catalog or [])
        + "\n"
        + build_user_content(
            publisher_code, book_code, toc_text, file_heads, file_serials
        )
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
    component_catalog: list[str],
) -> list[dict]:
    """Send single batch classification request to Ollama. Returns [] on failure."""
    client = OpenAI(
        base_url=LLM_CONFIG["base_url"],
        api_key=LLM_CONFIG["api_key"],
    )
    # Static rules go in the system message, per-request data in the user
    # message. Keeping the large static block first lets caching layers reuse it.
    system_instruction = build_system_instruction(component_catalog)
    user_content = build_user_content(
        publisher_code, book_code, toc_text, file_heads, file_serials
    )
    try:
        response = client.chat.completions.create(
            model=LLM_CONFIG["model"],
            messages=[
                {"role": "system", "content": system_instruction},
                {"role": "user", "content": user_content},
            ],
            temperature=0,
        )
        raw = response.choices[0].message.content or ""
    except Exception:
        return []
    return parse_llm_response(raw)
