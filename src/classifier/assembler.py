# src/classifier/assembler.py
import re
from pathlib import Path
from classifier.models import ClassifiedFile, UnclassifiedFile, ClassifyResponse
from classifier.config import COMPONENT_REGISTRY
from classifier.scanner import extract_filename_serial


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


def _pad_serial(serial: str) -> str:
    """Zero-pad the numeric prefix of a filename serial, preserving any alpha suffix.

    '3a' → '03a',  '13' → '13',  '5' → '05'
    """
    m = re.match(r'^(\d+)([a-zA-Z]*)$', serial)
    if not m:
        return serial
    num, suffix = m.groups()
    return num.zfill(2) + suffix


def _seq_for(filename: str, fallback: str, *, keep_suffix: bool = True) -> str:
    """Return the padded serial from filename when present, else fallback.

    keep_suffix=True  → '3a' becomes '03a'  (used for parts)
    keep_suffix=False → '3a' becomes '03'   (used for chapters — alpha suffix is a part marker only)
    """
    serial = extract_filename_serial(filename)
    if not serial:
        return fallback
    padded = _pad_serial(serial)
    if not keep_suffix:
        m = re.match(r'^(\d+)', padded)
        return m.group(1) if m else padded
    return padded


def _resolve_section(component_code: str, llm_section: str) -> str:
    """Override section only for numbered codes where the LLM is unreliable.

    S001/S002… → part, C001/C002… → chapter, A001/A002… → backmatter.
    All other codes (SER, EPI, INT, CONC …) trust the LLM's section field
    because they can appear in different sections depending on the book.
    """
    code = component_code.upper()
    if len(code) > 1 and code[0] == "S" and code[1:].isdigit():
        return "part"
    if len(code) > 1 and code[0] == "C" and code[1:].isdigit():
        return "chapter"
    if len(code) > 1 and code[0] == "A" and code[1:].isdigit():
        return "backmatter"
    return llm_section


def assemble(
    llm_results: list[dict],
    figure_paths: list[str],
    table_paths: list[str],
    other_paths: list[str],
    publisher_code: str,
    book_code: str,
) -> ClassifyResponse:
    frontmatter: list[dict] = []
    chapters: list[dict] = []
    parts: list[dict] = []
    backmatter: list[dict] = []
    index_items: list[dict] = []

    for item in llm_results:
        code = item.get("component_code", "")
        section = _resolve_section(code, item.get("section", ""))
        if section == "frontmatter":
            frontmatter.append(item)
        elif section == "chapter":
            chapters.append(item)
        elif section == "part":
            parts.append(item)
        elif section == "backmatter":
            if code == "IDX":
                index_items.append(item)
            else:
                backmatter.append(item)

    # Sort chapters and parts by number
    chapters.sort(key=lambda x: _chapter_number_from_code(x.get("component_code", "")))
    parts.sort(key=lambda x: _chapter_number_from_code(x.get("component_code", "")))

    # Last chapter sequence number determines backmatter start
    last_chapter_seq = len(chapters) + len(parts)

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

    # Chapters — alpha suffix in serial is a part-position marker, not meaningful for chapters
    for item in chapters:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        fallback = str(_chapter_number_from_code(component_code)).zfill(2)
        seq = _seq_for(fname, fallback, keep_suffix=False)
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

    # Parts — serial from filename preferred over part-number derived from component_code
    for item in parts:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        fallback = str(_chapter_number_from_code(component_code)).zfill(2)
        seq = _seq_for(fname, fallback)
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, component_code, ext),
            component_type="part",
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
        seq = _seq_for(fname, str(i).zfill(2))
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

    # Index — always last; each index gets its own incrementing sequence to avoid filename collisions
    index_start = last_chapter_seq + len(backmatter) + 1
    for i, item in enumerate(index_items, start=index_start):
        fname = item["original_filename"]
        ext = Path(fname).suffix
        seq = _seq_for(fname, str(i).zfill(2))
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, "IDX", ext),
            component_type="backmatter",
            component_code="IDX",
            component_label=item.get("component_label", "Index"),
            sequence=seq,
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
            classification_method="filename",
            confidence="high",
        ))

    # Tables — recognised, not renamed
    for path in table_paths:
        fname = Path(path).name
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=None,
            component_type="table",
            component_code="TBL",
            component_label="Table",
            sequence=None,
            classification_method="filename",
            confidence="high",
        ))

    # Detect new_filename collisions — mark later duplicates without altering their new_filename
    seen: dict[str, str] = {}  # new_filename → original_filename of first assignment
    for cf in classified:
        if cf.new_filename is None:
            continue
        if cf.new_filename in seen:
            cf.filename_conflict = seen[cf.new_filename]
        else:
            seen[cf.new_filename] = cf.original_filename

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
